"""CPU smoke tests for UNIC_Q4 — no GPU, no dataset, no money.

Run:  python -m UNIC_Q4.tests.test_sanity   (from the project root)

T1  identity-init: AUFEHeads at step 0 is numerically ~ a no-op (u == z when
    disabled; ||u - z|| tiny when enabled, gate ~ sigmoid(4)).
T2  L_extra sanity check of the plan [derived]: SetCriterionQ4.loss_tokens with
    lambda_a=0 & enable_unc=False equals upstream SetCriterion.loss_tokens on
    identical random inputs (same border geometry, same reduction).
T3  full-model CPU forward (part=True and part=False/EMA) on a random image:
    output keys/shapes consistent, losses finite, backward() runs.
T4  checkpoint round trip: save (model+ema+optimizer+scheduler+epoch+rng) ->
    reload into a FRESH model -> identical parameters + RNG stream. This is
    the resume path the Modal credit-switch workflow relies on.
T5  L_rank: hand-built case where ordering is wrong -> positive loss; ordering
    correct with margin -> zero loss.
"""
import math
import sys
import types

import torch

from .. import path_setup  # noqa: F401
from ..aufe_heads import AUFEHeads
from ..losses_q4 import SetCriterionQ4
from ..conditional_detr_q4 import build_q4

from models.conditional_detr import SetCriterion
from models.matcher import build_matcher


def make_args(**over):
    """Minimal arg namespace matching upstream defaults."""
    d = dict(lr=1e-4, lr_backbone=1e-5, backbone='resnet50', dilation=False,
             position_embedding='sine', enc_layers=2, dec_layers=2,
             dim_feedforward=256, hidden_dim=256, dropout=0.0, nheads=8,
             num_queries=90, pre_norm=False, aux_loss=True,
             set_cost_class=0.4, set_cost_bbox=1, set_cost_giou=0.4,
             token_loss_coef=1.0, cls_loss_coef=0.06, bbox_loss_coef=1,
             giou_loss_coef=0.4, focal_alpha=0.25, device='cpu',
             outpainting=True, masks=False,
             aes_dim=32, enable_aes=True, enable_unc=True,
             lambda_a=1.0, rank_coef=0.1, rank_delta=0.5, rank_tau=0.1)
    d.update(over)
    return types.SimpleNamespace(**d)


def t1_identity_init():
    torch.manual_seed(0)
    z = torch.randn(37, 1, 256)
    # disabled -> exact passthrough
    off = AUFEHeads(256, 32, enable_aes=False, enable_unc=False)
    u, a, s = off(z)
    assert torch.equal(u, z) and a.abs().max() == 0 and s.abs().max() == 0
    # enabled -> s == 0 exactly, gate == sigmoid(4), u == gate * z
    on = AUFEHeads(256, 32, enable_aes=True, enable_unc=True)
    u, a, s = on(z)
    assert s.abs().max().item() == 0.0, "H_unc must start at exactly 0"
    gate = torch.sigmoid(torch.tensor(4.0))
    assert torch.allclose(u, z * gate, atol=1e-5), \
        f"step-0 fuse must be identity: max dev {(u - z * gate).abs().max():.2e}"
    print("T1 PASS  identity init (s=0, u = sigmoid(4)*z, off-mode exact)")


def _rand_token_case(seed=0):
    """Random memory/EMA pair + outpainting box mimicking real shapes."""
    g = torch.Generator().manual_seed(seed)
    H, W = 33, 49                       # EMA full-image grid
    h, w = 42, 62                       # outpaint grid (0.2 border)
    mem_pre = [torch.randn(1, 256, h, w, generator=g, requires_grad=True)]
    mem_gt = [torch.randn(1, 256, H, W, generator=g)]
    target = {'outpainting': torch.tensor([3, 1, 47, 31])}
    return mem_pre, mem_gt, [target]


def t2_lextra_equivalence():
    mem_pre, mem_gt, targets = _rand_token_case()
    matcher = build_matcher(make_args())

    up = SetCriterion(1, matcher, {}, 0.25, [])
    ref = up.loss_tokens({'memory': mem_pre}, targets,
                         {'memory': mem_gt}, None, 1)['loss_tokens']

    q4 = SetCriterionQ4(1, matcher, {}, 0.25, [], lambda_a=0.0,
                        enable_aes=False, enable_unc=False)
    got = q4.loss_tokens({'memory': mem_pre, 'aes_map': None, 'unc_map': None},
                         targets, {'memory': mem_gt}, None, 1)['loss_tokens']
    assert torch.allclose(ref, got, atol=1e-6), f"ref={ref.item()} got={got.item()}"

    # and with unc enabled but s=0 maps -> still equal (exp(0)*r+0)
    unc0 = [torch.zeros(1, 1, 42, 62)]
    q4u = SetCriterionQ4(1, matcher, {}, 0.25, [], lambda_a=0.0,
                         enable_aes=False, enable_unc=True)
    got_u = q4u.loss_tokens({'memory': mem_pre, 'aes_map': None, 'unc_map': unc0},
                            targets, {'memory': mem_gt}, None, 1)['loss_tokens']
    assert torch.allclose(ref, got_u, atol=1e-6), f"ref={ref.item()} got_u={got_u.item()}"
    print(f"T2 PASS  lambda_a=0, s=0  ->  L_ext^AU == L_extra == {ref.item():.6f}")


def t3_full_forward():
    torch.manual_seed(0)
    args = make_args()
    model, criterion, _ = build_q4(args)
    model.eval()  # frozen BN stats; dropout 0 anyway

    from util.misc import NestedTensor
    img = torch.randn(1, 3, 256, 320)
    mask = torch.zeros(1, 256, 320, dtype=torch.bool)
    samples = NestedTensor(img, mask)

    out = model(samples, True, 'soft')
    for k in ('pred_logits', 'pred_boxes', 'memory', 'memory_fused',
              'aes_map', 'unc_map'):
        assert k in out, f"missing output key {k}"
    assert out['pred_logits'].shape == (1, 90, 1)
    assert out['pred_boxes'].shape == (1, 90, 4)
    m, mf = out['memory'][0], out['memory_fused'][0]
    assert m.shape == mf.shape and m.shape[1] == 256
    assert out['aes_map'][0].shape[1] == 32 and out['unc_map'][0].shape[1] == 1

    out_ema = model(samples, False, 'soft')
    assert 'memory' in out_ema

    # criterion end-to-end + backward
    h, w = m.shape[2], m.shape[3]
    H, W = out_ema['memory'][0].shape[2], out_ema['memory'][0].shape[3]
    targets = [{
        'boxes': torch.tensor([[0.5, 0.5, 0.4, 0.4], [0.45, 0.5, 0.5, 0.5],
                               [0.5, 0.45, 0.45, 0.45]]),
        'labels': torch.zeros(3, dtype=torch.int64),
        'scores': torch.tensor([4.2, 3.1, 2.0]),
        'gt_flags': torch.tensor([1, 0, 0]),
        'outpainting': torch.tensor([round(w * 1 / 7.), round(h * 1 / 7.),
                                     round(w * 6 / 7.), round(h * 6 / 7.)]),
        'aes_teacher': torch.randn(32, 16, 16),
    }]
    model.train()
    out = model(samples, True, 'soft')
    loss_dict = criterion(out, targets, out_ema, 'soft')
    total = sum(loss_dict[k] * criterion.weight_dict[k]
                for k in loss_dict if k in criterion.weight_dict)
    assert math.isfinite(total.item()), f"non-finite loss {loss_dict}"
    assert 'loss_rank' in loss_dict and 'loss_tokens' in loss_dict
    total.backward()
    grads = [p.grad.abs().sum().item() for p in model.transformer.aufe.parameters()
             if p.grad is not None]
    assert len(grads) > 0 and sum(grads) > 0, "AUFE heads got no gradient"
    print(f"T3 PASS  forward+criterion+backward, total={total.item():.4f}, "
          f"loss_tokens={loss_dict['loss_tokens'].item():.4f}, "
          f"loss_rank={loss_dict['loss_rank'].item():.4f}")


def t4_checkpoint_roundtrip(tmp="_smoke_ckpt.pth"):
    import os
    import numpy as np
    import random as pyrandom
    from ema_pytorch import EMA
    from ..train_q4 import rng_state_dict, load_rng_state

    args = make_args()
    torch.manual_seed(7)
    model, _, _ = build_q4(args)
    ema = EMA(model, beta=0.995, update_every=10)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    sch = torch.optim.lr_scheduler.StepLR(opt, 30)

    # advance RNG streams so the state is non-trivial, then capture it
    torch.randn(100); np.random.rand(10); pyrandom.random()
    ckpt = {'model': model.state_dict(), 'ema': ema.state_dict(),
            'optimizer': opt.state_dict(), 'lr_scheduler': sch.state_dict(),
            'epoch': 3, 'rng': rng_state_dict()}
    torch.save(ckpt, tmp)
    ref_next = torch.randn(5)          # what the captured stream produces next

    loaded = torch.load(tmp, map_location='cpu', weights_only=False)
    torch.manual_seed(999)             # scramble everything
    model2, _, _ = build_q4(args)
    model2.load_state_dict(loaded['model'], strict=True)
    ema2 = EMA(model2, beta=0.995, update_every=10)
    ema2.load_state_dict(loaded['ema'], strict=False)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-4)
    opt2.load_state_dict(loaded['optimizer'])
    sch2 = torch.optim.lr_scheduler.StepLR(opt2, 30)
    sch2.load_state_dict(loaded['lr_scheduler'])
    load_rng_state(loaded['rng'])

    for (n1, p1), (n2, p2) in zip(model.named_parameters(), model2.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2), f"param mismatch {n1}"
    assert torch.equal(torch.randn(5), ref_next), "RNG stream not restored"
    assert loaded['epoch'] + 1 == 4
    os.remove(tmp)
    print("T4 PASS  checkpoint round trip (params + EMA + optim + RNG stream)")


def t5_rank_loss():
    matcher = build_matcher(make_args())
    q4 = SetCriterionQ4(1, matcher, {}, 0.25, [], rank_delta=0.5, rank_tau=0.1)

    boxes = torch.tensor([[0.3, 0.3, 0.2, 0.2], [0.7, 0.7, 0.2, 0.2]])
    logits = torch.zeros(1, 2, 1)
    logits[0, 0, 0] = -4.0   # good crop scored LOW  -> violation
    logits[0, 1, 0] = 4.0
    out = {'pred_logits': logits, 'pred_boxes': boxes.unsqueeze(0), 'memory': [None]}
    tgt = [{'boxes': boxes, 'scores': torch.tensor([4.5, 2.0])}]
    bad = q4.loss_rank(out, tgt, None, None, 1)['loss_rank']
    assert bad.item() > 0.5, f"violated order must be penalised, got {bad.item()}"

    logits2 = logits.flip(1)  # now good crop scored high -> margin satisfied
    out2 = {'pred_logits': logits2, 'pred_boxes': boxes.unsqueeze(0), 'memory': [None]}
    good = q4.loss_rank(out2, tgt, None, None, 1)['loss_rank']
    assert good.item() == 0.0, f"correct order must be zero, got {good.item()}"
    print(f"T5 PASS  L_rank: violation={bad.item():.3f} > 0, satisfied={good.item():.1f}")


if __name__ == '__main__':
    torch.set_grad_enabled(True)
    t1_identity_init()
    t2_lextra_equivalence()
    t5_rank_loss()
    t4_checkpoint_roundtrip()
    t3_full_forward()          # heaviest last (builds ResNet-50)
    print("\nALL SMOKE TESTS PASS")
