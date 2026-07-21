"""ConditionalDETRQ4 + build_q4 — Q4 model assembly (paper 034 / C-005).

ConditionalDETRQ4 subclasses upstream ConditionalDETR:
  * part=False (EMA / full image): delegated to upstream forward, untouched.
  * part=True: same head math as upstream, but unpacks TransformerQ4's 6-tuple
    and exports four memory-like outputs:
      outputs['memory']       = RAW z_i map   (upstream key, feeds L_ext^AU —
                                keeps upstream semantics so the lambda_a=0,s=0
                                sanity check reduces exactly to L_extra)
      outputs['memory_fused'] = u_i map the decoder actually consumed
      outputs['aes_map']      = a_i map  [1,aes_dim,h,w] per sample
      outputs['unc_map']      = s_i map  [1,1,h,w]      per sample

build_q4(args) mirrors upstream models.conditional_detr.build() with:
  * TransformerQ4 instead of Transformer,
  * SetCriterionQ4 instead of SetCriterion,
  * 'loss_rank' added to weight_dict AFTER the aux expansion (final layer only),
  * everything else (num_classes=1, matcher, coefs, aux handling) identical.

Baseline-error fix carried here (report item "DETR-R50 init"):
  load_detr_r50_pretrain() loads the verified facebook DETR-R50 checkpoint and
  reports HOW MANY tensors actually matched, instead of upstream's silent
  strict=False resume of a non-existent path (main.py:121).
"""
import torch

from . import path_setup  # noqa: F401
from models.conditional_detr import (ConditionalDETR, PostProcess)
from models.backbone import build_backbone
from models.matcher import build_matcher
from util.misc import nested_tensor_from_tensor_list, inverse_sigmoid

from .transformer_q4 import build_transformer_q4
from .losses_q4 import SetCriterionQ4

DETR_R50_URL = "https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth"


class ConditionalDETRQ4(ConditionalDETR):
    def forward(self, samples, part, label_class):
        if not part:
            return super().forward(samples, part, label_class)

        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)

        features, pos = self.backbone(samples)
        src, mask = features[-1].decompose()
        assert mask is not None

        (hs, reference, memory_fused, memory_raw,
         aes_map, unc_map) = self.transformer(self.input_proj(src), mask,
                                              self.query_embed.weight, pos[-1],
                                              part, label_class)

        reference_before_sigmoid = inverse_sigmoid(reference)
        outputs_coords = []
        for lvl in range(hs.shape[0]):
            tmp = self.bbox_embed(hs[lvl])
            tmp[..., :2] = tmp[..., :2] + reference_before_sigmoid
            outputs_coords.append(tmp.sigmoid())
        outputs_coord = torch.stack(outputs_coords)

        outputs_class = self.class_embed(hs)
        out = {'pred_logits': outputs_class[-1],
               'pred_boxes': outputs_coord[-1],
               'memory': memory_raw,
               'memory_fused': memory_fused,
               'aes_map': aes_map,
               'unc_map': unc_map}
        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(outputs_class, outputs_coord)
        return out


def load_detr_r50_pretrain(model, checkpoint_path=None, verbose=True):
    """Initialize backbone+transformer from the official DETR-R50 checkpoint.

    Loads from `checkpoint_path` if given (Modal volume / local cache),
    otherwise downloads from DETR_R50_URL via torch.hub. Returns
    (n_loaded, n_model_tensors) and PRINTS the count — a near-zero count means
    the init silently failed, which is exactly the baseline bug we are fixing.
    """
    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    else:
        ckpt = torch.hub.load_state_dict_from_url(DETR_R50_URL, map_location='cpu',
                                                  check_hash=False)
    state = ckpt['model'] if 'model' in ckpt else ckpt

    model_state = model.state_dict()
    loadable = {}
    for k, v in state.items():
        if k in model_state and model_state[k].shape == v.shape:
            loadable[k] = v
    missing = model.load_state_dict(loadable, strict=False)
    if verbose:
        print(f"[detr-r50 init] matched {len(loadable)}/{len(model_state)} tensors "
              f"(skipped from ckpt: {len(state) - len(loadable)})")
    if len(loadable) < 50:
        raise RuntimeError(
            f"DETR-R50 init matched only {len(loadable)} tensors — the "
            "checkpoint layout does not fit this model; refusing to train "
            "from a silently-random init.")
    return len(loadable), len(model_state)


def build_q4(args):
    """Mirror of upstream build() with Q4 components. args needs the upstream
    fields PLUS: aes_dim, enable_aes, enable_unc, lambda_a, rank_coef,
    rank_delta, rank_tau."""
    num_classes = 1
    device = torch.device(args.device)

    backbone = build_backbone(args)
    transformer = build_transformer_q4(args)

    model = ConditionalDETRQ4(
        backbone,
        transformer,
        num_classes=num_classes,
        num_queries=args.num_queries,
        aux_loss=args.aux_loss,
    )

    matcher = build_matcher(args)
    weight_dict = {'loss_ce': args.cls_loss_coef, 'loss_bbox': args.bbox_loss_coef}
    weight_dict['loss_giou'] = args.giou_loss_coef
    if args.outpainting:
        weight_dict["loss_tokens"] = args.token_loss_coef
    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update({k + f'_{i}': v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)
    # rank loss: FINAL layer only -> added after aux expansion on purpose.
    enable_rank = getattr(args, 'rank_coef', 0.0) > 0
    if enable_rank:
        weight_dict['loss_rank'] = args.rank_coef

    losses = ['labels', 'boxes', 'cardinality']
    if args.outpainting:
        losses = losses + ["tokens"]
    if enable_rank:
        losses = losses + ["rank"]

    criterion = SetCriterionQ4(
        num_classes, matcher=matcher, weight_dict=weight_dict,
        focal_alpha=args.focal_alpha, losses=losses,
        lambda_a=getattr(args, 'lambda_a', 1.0),
        rank_delta=getattr(args, 'rank_delta', 0.5),
        rank_tau=getattr(args, 'rank_tau', 0.1),
        enable_aes=args.enable_aes,
        enable_unc=args.enable_unc,
    )
    criterion.to(device)
    postprocessors = {'bbox': PostProcess()}
    return model, criterion, postprocessors
