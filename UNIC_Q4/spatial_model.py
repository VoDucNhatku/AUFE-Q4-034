"""Build the separate U/A/V/O pilot without importing legacy datasets/trainers."""
from types import SimpleNamespace
from . import path_setup  # noqa: F401
from models.conditional_detr import ConditionalDETR, SetCriterion
from models.backbone import build_backbone
from models.matcher import build_matcher
from models.transformer import Transformer
from .conditional_detr_q4 import ConditionalDETRQ4, load_detr_r50_pretrain
from .transformer_spatial import TransformerSpatial
from .position_spatial import IntegerSinePosition


def model_args(device='cpu'):
    return SimpleNamespace(device=device, lr_backbone=1e-5, backbone='resnet50',
        dilation=False, masks=False, position_embedding='sine', hidden_dim=256,
        nheads=8, enc_layers=6, dec_layers=6, dim_feedforward=2048, dropout=.1,
        pre_norm=False, num_queries=90, aux_loss=True, set_cost_class=.4,
        set_cost_bbox=1., set_cost_giou=.4)


def build_spatial(arm, args=None, backbone=None):
    if arm not in ('U', 'A', 'V', 'O'):
        raise ValueError(arm)
    args = args or model_args()
    if backbone is None:
        backbone = build_backbone(args)
        backbone[1] = IntegerSinePosition(args.hidden_dim//2, normalize=True)
    cls = Transformer if arm == 'U' else TransformerSpatial
    transformer = cls(d_model=args.hidden_dim, dropout=args.dropout, nhead=args.nheads,
        num_queries=args.num_queries, dim_feedforward=args.dim_feedforward,
        num_encoder_layers=args.enc_layers, num_decoder_layers=args.dec_layers,
        normalize_before=args.pre_norm, return_intermediate_dec=True)
    transformer.position_embedding = IntegerSinePosition(args.hidden_dim//2, normalize=True)
    model_class = ConditionalDETR if arm == 'U' else ConditionalDETRQ4
    model = model_class(backbone, transformer, 1, args.num_queries, aux_loss=args.aux_loss)
    weights = {'loss_ce': .06, 'loss_bbox': 1., 'loss_giou': .4, 'loss_tokens': 1.}
    if args.aux_loss:
        base_weights = weights.copy()
        weights.update({f'{key}_{i}': value for i in range(args.dec_layers - 1)
                        for key, value in base_weights.items()})
    criterion = SetCriterion(1, build_matcher(args), weights, .25,
                             ['labels', 'boxes', 'cardinality', 'tokens'])
    return model, criterion
