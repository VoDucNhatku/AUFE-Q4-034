"""CPU source-level counterexamples; these are NOT trained-model results."""
import ast
import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT
sys.dont_write_bytecode = True


def extract(relative, name, namespace, class_name=None):
    path = REPO / relative
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = tree.body
    if class_name:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef)
                     and n.name == class_name).body
    node = next(n for n in nodes if getattr(n, "name", None) == name)
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


def load_module(relative, name):
    spec = importlib.util.spec_from_file_location(name, REPO / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    torch.manual_seed(7)
    box = load_module("UNIC/util/box_ops.py", "aufe_probe_box")
    heads = load_module("UNIC_Q4/aufe_heads.py", "aufe_probe_heads")
    ns = {"torch": torch, "box_cxcywh_to_xyxy": box.box_cxcywh_to_xyxy,
          "generalized_box_iou": box.generalized_box_iou}
    rank = extract("UNIC_Q4/losses_q4.py", "loss_rank", ns, "SetCriterionQ4")
    criterion = SimpleNamespace(rank_delta=.5, rank_tau=.1, rank_max_pairs=512)

    # Actual rank function: the high/low crops map to q0, middle crop to q1.
    predicted = torch.tensor([[[.4, .4, .3, .3], [.8, .8, .2, .2]]],
                             requires_grad=True)
    ground_truth = torch.tensor([[.4, .4, .3, .3], [.8, .8, .2, .2],
                                 [.41, .4, .3, .3]])
    logits = torch.zeros(1, 2, 1, requires_grad=True)
    output = {"memory": [], "pred_logits": logits, "pred_boxes": predicted}
    target = {"boxes": ground_truth, "scores": torch.tensor([4.5, 3.5, 2.5])}
    assignments = box.generalized_box_iou(
        box.box_cxcywh_to_xyxy(predicted[0]),
        box.box_cxcywh_to_xyxy(ground_truth)).argmax(0)
    loss = rank(criterion, output, [target], None, None, None)["loss_rank"]
    loss.backward()
    rank_probe = {
        "gt_to_query": assignments.tolist(),
        "mos": target["scores"].tolist(), "loss": float(loss.detach()),
        "logit_grad": logits.grad.tolist(),
        "box_grad_is_none": predicted.grad is None,
        "explanation": "q0>q1 and q1>q0 are incompatible; q0>q0 is impossible. "
                       "At equal scores the exact implemented loss has zero logit gradient.",
    }
    assert assignments.tolist() == [0, 1, 0]
    assert float(logits.grad.abs().max()) == 0
    assert predicted.grad is None

    # A differentiable downstream objective DOES reach H_unc through the gate.
    module = heads.AUFEHeads(d_model=4, aes_dim=2)
    z = torch.arange(1., 25.).reshape(3, 2, 4) / 24
    u, _, _ = module(z)
    u.square().mean().backward()
    connectivity = {
        "h_unc_gradient_norm": float(module.h_unc.weight.grad.norm()),
        "gate_alpha_gradient": float(module.gate_alpha.grad),
        "gate_beta_gradient": float(module.gate_beta.grad),
        "scope": "Downstream differentiable proxy, not a trained DETR composition loss. "
                 "This establishes connectivity, not actual gradient-conflict frequency.",
    }
    assert connectivity["h_unc_gradient_norm"] > 0

    # Exact upstream horizontal flip + exact TeacherDataset wrapper.
    flip = extract("UNIC/datasets/transforms.py", "hflip",
                   {"torch": torch, "F": TF})
    TeacherDataset = extract("UNIC_Q4/train_q4.py", "TeacherDataset",
                             {"torch": torch, "np": np, "Path": Path})
    pixels = np.tile(np.array([10, 40, 80, 160], dtype=np.uint8), (2, 1))
    image = Image.fromarray(np.stack([pixels] * 3, axis=-1))
    flipped, flipped_full, flipped_target = flip(
        image, image, {"image_id": torch.tensor([1])})

    class AlreadyFlippedDataset:
        def __len__(self):
            return 1

        def __getitem__(self, idx):
            return flipped, flipped_full, flipped_target.copy()

    with tempfile.TemporaryDirectory(prefix="aufe-probe-") as temp:
        teacher = pixels.astype(np.float32)[None]
        np.save(Path(temp) / "1.npy", teacher)
        _, _, t = TeacherDataset(AlreadyFlippedDataset(), temp)[0]
        loaded = t["aes_teacher"].numpy()
        flip_probe = {
            "original_row": pixels[0].tolist(),
            "image_row_after_upstream_flip": np.asarray(flipped)[0, :, 0].tolist(),
            "teacher_row_after_wrapper": loaded[0, 0].tolist(),
            "teacher_matches_flipped_coordinates": bool(np.array_equal(
                loaded, teacher[..., ::-1])),
            "scope": "Forced flip branch; training default probability is 0.5. "
                     "Semantic teacher equivariance is a separate question.",
        }
    assert not flip_probe["teacher_matches_flipped_coordinates"]

    # Two metrics refer to different target sets; equal best-GT IoU is possible.
    best = torch.tensor([[0., 0., 1., 1.]])
    acceptable = torch.tensor([[-.1, 0., .9, 1.]])
    p = torch.tensor([[.1, 0., 1.1, 1.]])
    q = acceptable.clone()
    targets = torch.cat([best, acceptable])
    pi = box.box_iou(p, targets)[0]
    qi = box.box_iou(q, targets)[0]
    metric_probe = {
        "baseline_iou_best_gt": float(pi[0, 0]),
        "alternative_iou_best_gt": float(qi[0, 0]),
        "baseline_max_iou_acceptable_set": float(pi.max()),
        "alternative_max_iou_acceptable_set": float(qi.max()),
        "baseline_hit_085": bool(pi.max() > .85),
        "alternative_hit_085": bool(qi.max() > .85),
        "scope": "Constructed acceptable-set example; no claim about test-set cause.",
    }
    assert abs(metric_probe["baseline_iou_best_gt"] -
               metric_probe["alternative_iou_best_gt"]) < 1e-6

    # The exact teacher feature MLP is affine at evaluation (no activation).
    build_head = extract("UNIC_Q4/precompute_teacher.py", "build_laion_head",
                         {"nn": torch.nn})
    feature_head = build_head()[:5].double().eval()
    x, y = torch.randn(2, 768, dtype=torch.float64)
    with torch.no_grad():
        affine_error = (feature_head(.3 * x + .7 * y) -
                        (.3 * feature_head(x) + .7 * feature_head(y))).abs().max()
    assert float(affine_error) < 1e-12

    # Center-crop coverage: landscape 400x200 -> shortest-edge 224 -> 448x224
    # -> central 224x224. Stretching that grid to the full scene is incorrect.
    center_crop = {
        "official_config_reference": "See notes/research-sources.md, S-04",
        "config_observed": {"do_center_crop": True, "size": 224, "crop_size": 224},
        "constructed_original_size": [400, 200],
        "teacher_original_x_coverage": [100, 300],
        "loss_assumed_original_x_coverage": [0, 400],
        "scope": "Geometry derived from official config + inspected preprocessing; "
                 "not measured on the original unpublished teacher files.",
    }
    # An active adapter head can initially have zero task gradient because
    # the identity-initialized fusion has a zero auxiliary block. Check two steps.
    active = heads.AUFEHeads(d_model=4, aes_dim=2,
                             enable_aes=True, enable_unc=False)
    optimizer = torch.optim.SGD(active.parameters(), lr=0.01)
    head_gradient_norms = []
    for _ in range(2):
        optimizer.zero_grad()
        active_u, _, _ = active(z)
        active_u.square().mean().backward()
        head_gradient_norms.append(float(active.h_aes.weight.grad.norm()))
        optimizer.step()
    assert head_gradient_norms[0] == 0
    assert head_gradient_norms[1] > 0

    # Execute the original meter property on a 10-image constructed example.
    meter_property = extract("UNIC/util/misc.py", "global_avg_true", {},
                             "SmoothedValue")
    observed_meter = meter_property.fget(SimpleNamespace(total=10., count=10))
    assert abs(observed_meter - 10 / 349) < 1e-12
    assert observed_meter != 1.0

    files = ["UNIC_Q4/losses_q4.py", "UNIC_Q4/aufe_heads.py",
             "UNIC_Q4/train_q4.py", "UNIC_Q4/precompute_teacher.py",
             "UNIC/datasets/transforms.py", "UNIC/util/box_ops.py"]
    result = {
        "evidence_class": "OBSERVED_VERIFIED source-level CPU counterexamples",
        "not_evidence_of": "Training improvement, test significance, or rejection causality",
        "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
        "source_sha256": {p: hashlib.sha256((REPO / p).read_bytes()).hexdigest()
                          for p in files},
        "source_sha256_normalized_lf": {p: hashlib.sha256((REPO / p).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
                                        for p in files},
        "ranking_collision_and_cycle": rank_probe,
        "uncertainty_gradient_connectivity": connectivity,
        "teacher_horizontal_flip": flip_probe,
        "metrics_counterexample": metric_probe,
        "teacher_mlp_affine_max_error": float(affine_error),
        "teacher_center_crop_geometry": center_crop,
        "active_adapter_head_task_gradients": {
            "step0": head_gradient_norms[0], "step1": head_gradient_norms[1],
            "scope": "Existing border-only adapter on a constructed task proxy; not the proposed all-token architecture or a trained-model result."
        },
        "legacy_meter_denominator": {
            "images": 10, "hits": 10, "legacy_output": observed_meter,
            "correct_example_accuracy": 1.0,
            "scope": "Exact source property; legacy denominator349 is invalid for this constructed 10-image evaluation. No finding about historical349-image runs."
        },
    }
    destination = ROOT / "notes" / "evidence" / "legacy-mechanisms.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
