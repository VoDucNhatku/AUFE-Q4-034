"""make_comparison.py — qualitative side-by-side of the ablation variants.

Builds the figure style used by the cropping literature (one row per test
image; one column per method) but with our OWN ablation runs as the columns:

    Input | Baseline | Aes-only | Unc-only | AUFE | AUFE+Rank

We deliberately do NOT include external methods (VFN, GAIC, CGS, ...): we hold
no weights or published crops for them, and drawing a crop under someone
else's name without running their model would be fabricated evidence. All
comparisons here are against the internal baseline, exactly as the paper's
tables are.

Geometry (verified against the upstream code, do not "simplify"):
  * `pred_boxes` are normalised to the OUTPAINTED CANVAS
    (datasets/transforms.py:176-185), not to the input image. The same frame
    make_heatmap.py draws in.
  * `small_sign_in_all` (datasets/coco.py:139) is the init view's box
    normalised by the ORIGINAL image size, and the val transform is only
    RandomResize+Normalize (no horizontal flip, coco.py:237-241), so it is
    safe to use for locating the init view inside the original file.
  * The canvas/init ratio is recovered EXACTLY from the outpaint grid returned
    by the model (Hg/h_feat, Wg/w_feat) rather than assuming a flat 1.4, since
    transforms.py rounds the pad to whole feature cells.

Because the init view is a sub-crop of the original photograph, the ring
around it is filled with the REAL surrounding pixels the model was never
shown. A predicted crop that reaches into that ring can therefore be judged on
content, which is the point of unbounded composition. Where the ring falls
outside the original file it is left neutral grey.

Usage (see modal_apps/034-q4/modal_app.py::comparison):
  python -m UNIC_Q4.make_comparison --outpainting --outside_ratio \
      --coco_path <GAICD_ROOT> --ckpt_root <checkpoints> \
      --runs "R0:0:0:Baseline,R3:1:1:AUFE" --num_images 4 --cmp_out out/cmp
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, SequentialSampler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from . import path_setup  # noqa: F401  — must precede upstream imports
import util.misc as utils
from datasets import build_dataset
from util.box_ops import box_cxcywh_to_xyxy

from .conditional_detr_q4 import build_q4
from .train_q4 import get_args_parser
from .make_heatmap import _recover_inner

_GREY = 0.90


def get_comparison_args_parser():
    parent = get_args_parser()
    p = argparse.ArgumentParser("AUFE-Q4 qualitative comparison",
                                parents=[parent], add_help=False)
    p.add_argument("--ckpt_root", default="/vol/checkpoints",
                   help="dir holding <run>/checkpoint.pth for each run")
    p.add_argument("--runs", default="R0:0:0:Baseline,R1:1:0:Aes-only,"
                                     "R2:0:1:Unc-only,R3:1:1:AUFE,"
                                     "R4:1:1:AUFE+Rank",
                   help="comma list of run:enable_aes:enable_unc:label")
    p.add_argument("--cmp_out", default="comparison", help="output dir")
    p.add_argument("--num_images", default=4, type=int,
                   help="rows drawn, chosen from the scanned pool")
    p.add_argument("--scan_images", default=60, type=int,
                   help="test images to run before selecting rows; selection is "
                        "by DISAGREEMENT between runs, never by who wins")
    p.add_argument("--no_gt", action="store_true",
                   help="omit the ground-truth (highest-MOS) reference column")
    p.add_argument("--row_px", default=260, type=int,
                   help="pixel height each panel is rendered at")
    return p


def _parse_runs(spec):
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        assert len(parts) == 4, f"bad --runs item {item!r} (want run:aes:unc:label)"
        out.append({"run": parts[0], "aes": int(parts[1]),
                    "unc": int(parts[2]), "label": parts[3]})
    return out


def _load_original(coco_path, image_id):
    """Locate the original test photograph (engine.py:213-217 convention)."""
    import cv2
    d = os.path.join(coco_path, "images", "test")
    hits = glob.glob(os.path.join(d, f"{image_id}.jpg"))
    if not hits:
        hits = glob.glob(os.path.join(d, f"0{image_id}_Large.jpg"))
    if not hits:
        return None
    img = cv2.imread(hits[0])
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def _build_canvas(orig, ss_all, grid_hw, row_px):
    """Compose the outpaint canvas in original-image pixels.

    Returns (canvas [h,w,3] in [0,1], inner rect (r0,c0,ih,iw) of the init
    view inside it) — or None when the geometry cannot be trusted."""
    import cv2
    H, W = orig.shape[:2]
    Hg, Wg = grid_hw
    h_feat, hpad = _recover_inner(Hg)
    w_feat, wpad = _recover_inner(Wg)
    if h_feat <= 0 or w_feat <= 0:
        return None

    ix0, iy0, ix1, iy1 = (float(ss_all[0]) * W, float(ss_all[1]) * H,
                          float(ss_all[2]) * W, float(ss_all[3]) * H)
    init_w, init_h = ix1 - ix0, iy1 - iy0
    if init_w < 8 or init_h < 8:
        return None

    # exact canvas extent implied by the feature-grid padding
    can_w = init_w * (Wg / w_feat)
    can_h = init_h * (Hg / h_feat)
    cx0 = ix0 - init_w * (wpad / w_feat)
    cy0 = iy0 - init_h * (hpad / h_feat)

    scale = row_px / can_h
    out_h, out_w = int(round(can_h * scale)), int(round(can_w * scale))
    canvas = np.full((out_h, out_w, 3), _GREY, dtype=np.float32)

    # paste whatever part of the original photo the canvas covers
    sx0, sy0 = int(np.floor(cx0)), int(np.floor(cy0))
    sx1, sy1 = int(np.ceil(cx0 + can_w)), int(np.ceil(cy0 + can_h))
    vx0, vy0 = max(sx0, 0), max(sy0, 0)
    vx1, vy1 = min(sx1, W), min(sy1, H)
    if vx1 > vx0 and vy1 > vy0:
        patch = orig[vy0:vy1, vx0:vx1]
        dx0 = int(round((vx0 - cx0) * scale))
        dy0 = int(round((vy0 - cy0) * scale))
        pw = max(int(round((vx1 - vx0) * scale)), 1)
        ph = max(int(round((vy1 - vy0) * scale)), 1)
        pw = min(pw, out_w - max(dx0, 0))
        ph = min(ph, out_h - max(dy0, 0))
        if pw > 0 and ph > 0 and dx0 < out_w and dy0 < out_h:
            resized = cv2.resize(patch, (pw, ph), interpolation=cv2.INTER_AREA)
            canvas[max(dy0, 0):max(dy0, 0) + ph,
                   max(dx0, 0):max(dx0, 0) + pw] = resized

    inner = (int(round((hpad / Hg) * out_h)), int(round((wpad / Wg) * out_w)),
             int(round((h_feat / Hg) * out_h)), int(round((w_feat / Wg) * out_w)))
    return canvas, inner


def _iou(a, b):
    """IoU of two xyxy boxes given as plain lists."""
    if a is None or b is None:
        return None
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(ix1 - ix0, 0.0), max(iy1 - iy0, 0.0)
    inter = iw * ih
    ua = max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0)
    ub = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
    den = ua + ub - inter
    return float(inter / den) if den > 0 else None


def _crop_by_box(canvas, box_xyxy):
    """Cut the predicted crop out of the canvas (box normalised to canvas)."""
    h, w = canvas.shape[:2]
    x0 = int(round(np.clip(box_xyxy[0], 0, 1) * w))
    y0 = int(round(np.clip(box_xyxy[1], 0, 1) * h))
    x1 = int(round(np.clip(box_xyxy[2], 0, 1) * w))
    y1 = int(round(np.clip(box_xyxy[3], 0, 1) * h))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return canvas[y0:y1, x0:x1]


@torch.no_grad()
def _predict(args, spec, n_images):
    """Top-1 canvas-normalised box + outpaint grid size, per image, for one run."""
    args.enable_aes, args.enable_unc = spec["aes"], spec["unc"]
    model, _, _ = build_q4(args)
    device = torch.device(args.device)
    model.to(device).eval()

    ckpt_path = Path(args.ckpt_root) / spec["run"] / "checkpoint.pth"
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    print(f"[cmp] {spec['run']} ({spec['label']}): epoch {ckpt.get('epoch','?')}, "
          f"missing={len(missing)} unexpected={len(unexpected)}")

    dataset = build_dataset(image_set="val", args=args)
    loader = DataLoader(dataset, batch_size=1, sampler=SequentialSampler(dataset),
                        drop_last=False, collate_fn=utils.collate_fn,
                        num_workers=args.num_workers)
    rows = []
    for samples, _all, targets in loader:
        if len(rows) >= n_images:
            break
        samples = samples.to(device)
        out = model(samples, True, "soft")
        prob = out["pred_logits"][0].sigmoid().squeeze(-1)
        best = int(prob.argmax().item())
        box = box_cxcywh_to_xyxy(out["pred_boxes"][0, best].unsqueeze(0))[0].tolist()
        Hg, Wg = out["unc_map"][0].shape[-2:]
        t = targets[0]

        # highest-MOS ground-truth crop, in the SAME canvas-normalised frame
        # (transforms.py:180-185 maps target boxes with pred boxes).
        gt_box = None
        if "boxes" in t and "scores" in t and t["boxes"].numel():
            keep = (t["gt_flags"] == 1) if "gt_flags" in t else None
            gb, gs = t["boxes"], t["scores"].flatten()
            if keep is not None and int(keep.sum()) > 0:
                gb, gs = gb[keep], gs[keep]
            if gb.numel():
                gt_box = box_cxcywh_to_xyxy(
                    gb[int(gs.argmax())].unsqueeze(0))[0].tolist()

        rows.append({
            "image_id": int(t["image_id"][0].item()),
            "box": box,
            "gt_box": gt_box,
            "grid": (int(Hg), int(Wg)),
            "ss_all": t["small_sign_in_all"].tolist()
                      if "small_sign_in_all" in t else None,
        })
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows


def main(args):
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.cmp_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = _parse_runs(args.runs)

    pool = max(args.scan_images, args.num_images)
    per_run = {}
    for spec in specs:
        per_run[spec["run"]] = _predict(args, spec, pool)

    ref_all = per_run[specs[0]["run"]]
    if not ref_all:
        print("[cmp] no images produced — nothing to draw")
        return

    # ---- aggregate over the WHOLE scanned pool, before any row selection --
    # Mean IoU between the top-1 predicted crop and the highest-MOS ground
    # truth. This is our own summary statistic, not a GAIC benchmark metric;
    # it exists so the qualitative rows below are read against the population
    # rather than mistaken for it.
    print(f"[cmp] --- mean IoU(top-1, best-MOS GT) over {len(ref_all)} images ---")
    for spec in specs:
        vals = []
        for x in per_run[spec["run"]]:
            gt = next((y["gt_box"] for y in ref_all
                       if y["image_id"] == x["image_id"]), None)
            v = _iou(x["box"], gt)
            if v is not None:
                vals.append(v)
        if vals:
            arr = np.asarray(vals)
            print(f"[cmp]   {spec['label']:<12} mean={arr.mean():.4f} "
                  f"median={np.median(arr):.4f} n={len(arr)}")

    # ---- row selection: LARGEST DISAGREEMENT between runs ----------------
    # Neutral with respect to which run wins; it only asks where the variants
    # actually differ, so the figure shows something instead of five identical
    # crops. The caption must state this selection rule.
    scored = []
    for idx, item in enumerate(ref_all):
        boxes = []
        for spec in specs:
            m = next((x for x in per_run[spec["run"]]
                      if x["image_id"] == item["image_id"]), None)
            if m is not None:
                boxes.append(m["box"])
        worst = 1.0
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                v = _iou(boxes[i], boxes[j])
                if v is not None:
                    worst = min(worst, v)
        scored.append((worst, idx))
    scored.sort(key=lambda p: p[0])          # smallest pairwise IoU first
    chosen = [ref_all[i] for _, i in scored[:args.num_images]]
    print("[cmp] selected by disagreement (min pairwise IoU): "
          + ", ".join(f"{ref_all[i]['image_id']}={s:.3f}"
                      for s, i in scored[:args.num_images]))

    ref = chosen
    n_rows = len(ref)
    show_gt = not args.no_gt
    n_cols = 1 + len(specs) + (1 if show_gt else 0)

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 2.05, n_rows * 1.95))
    axes = np.atleast_2d(axes)
    if axes.shape != (n_rows, n_cols):
        axes = axes.reshape(n_rows, n_cols)
    for ax in axes.ravel():
        ax.axis("off")

    drawn = 0
    for r, item in enumerate(ref):
        image_id = item["image_id"]
        if item["ss_all"] is None:
            continue
        orig = _load_original(args.coco_path, image_id)
        if orig is None:
            print(f"[cmp] original image for {image_id} not found — row skipped")
            continue
        built = _build_canvas(orig, item["ss_all"], item["grid"], args.row_px)
        if built is None:
            print(f"[cmp] geometry unusable for {image_id} — row skipped")
            continue
        canvas, (ir0, ic0, ih, iw) = built

        axes[r, 0].imshow(canvas)
        axes[r, 0].add_patch(Rectangle((ic0, ir0), iw, ih, fill=False,
                                       edgecolor="#8a8a8a", linewidth=1.0,
                                       linestyle="--"))
        if r == 0:
            axes[r, 0].set_title("Input", fontsize=9)

        gt_box = item.get("gt_box")
        for c, spec in enumerate(specs, start=1):
            rows = per_run[spec["run"]]
            match = next((x for x in rows if x["image_id"] == image_id), None)
            if match is None:
                continue
            crop = _crop_by_box(canvas, match["box"])
            if crop is None:
                continue
            axes[r, c].imshow(crop)
            if r == 0:
                axes[r, c].set_title(spec["label"], fontsize=9)
            iou = _iou(match["box"], gt_box)
            if iou is not None:
                axes[r, c].set_xlabel(f"IoU {iou:.2f}", fontsize=7)
                axes[r, c].axis("on")
                axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
                for sp in axes[r, c].spines.values():
                    sp.set_visible(False)

        if show_gt:
            gc = 1 + len(specs)
            gt_crop = _crop_by_box(canvas, gt_box) if gt_box else None
            if gt_crop is not None:
                axes[r, gc].imshow(gt_crop)
            if r == 0:
                axes[r, gc].set_title("GT (best MOS)", fontsize=9)
        drawn += 1

    fig.tight_layout()
    dst = out_dir / "comparison.png"
    fig.savefig(str(dst), dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"[cmp] wrote {dst} ({drawn} rows x {len(specs)} methods)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("AUFE-Q4 qualitative comparison",
                                     parents=[get_comparison_args_parser()])
    main(parser.parse_args())
