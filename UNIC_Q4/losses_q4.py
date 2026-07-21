"""SetCriterionQ4 — UNIC criterion extended with the two Q4 losses (C-005).

L^Q4 = L_comp + L_ext^AU + lambda_r * L_rank          [notes/034-pipeline-new.md §3]

  L_comp    : unchanged upstream (labels + boxes + cardinality).      [cited 034]
  L_ext^AU  : replaces loss_tokens.
              r_i = smooth_l1(z_i, sg(z_out_i)) + lambda_a * smooth_l1(a_i, sg(a_out_i))
              L   = (1/N) sum_i [ exp(-s_i) * r_i + s_i ]
              Kendall & Gal 2017 (heteroscedastic NLL) [cited]; applying it to
              feature extrapolation is [design - can thuc nghiem].
  L_rank    : sum over pairs (j,k) with m_j > m_k + delta of
              max(0, tau - (p_j - p_k)); m = per-crop GAICD MOS.
              Precedent: GAIC, Zeng et al. TPAMI 2020 [cited].

Reduction contract (sanity check of the plan, [derived]):
  the border-region slicing below is copied VERBATIM from upstream
  SetCriterion.loss_tokens (conditional_detr.py:250-397). With lambda_a = 0 and
  s_i = 0, exp(-s)*r + s == elementwise smooth_l1 averaged per position, and the
  per-image mean + sum-over-images accumulation equals upstream
  F.smooth_l1_loss(..., reduction='mean') summed per image — i.e. exactly
  L_extra. Verified numerically in tests/test_sanity.py.

Implementation choices that are OURS (documented as [design]):
  * s_i clamped to [-5, 5] (risk table of 034-new-plan.md: "s_i no / collapse").
  * a_out alignment: the precomputed teacher map (grid_g x grid_g x aes_dim) is
    bilinearly resized to the EMA feature grid (H, W) of each sample, then
    sliced with the SAME border geometry as z_out. (plan checklist item 3).
  * L_rank assignment: for each GT crop j, p_j = sigmoid(logit) of the query
    whose predicted box has max GIoU with crop j — mirrors how upstream
    label_smooth/get_score assigns per-crop MOS to anchors.
  * L_rank pair cap: at most `rank_max_pairs` random pairs per image, to bound
    the O(n_crops^2) cost.
"""
import torch
import torch.nn.functional as F

from . import path_setup  # noqa: F401
from models.conditional_detr import SetCriterion
from util.box_ops import box_cxcywh_to_xyxy, generalized_box_iou


class SetCriterionQ4(SetCriterion):
    def __init__(self, num_classes, matcher, weight_dict, focal_alpha, losses,
                 lambda_a: float = 1.0,
                 rank_delta: float = 0.5,
                 rank_tau: float = 0.1,
                 rank_max_pairs: int = 512,
                 s_clamp: float = 5.0,
                 enable_aes: bool = True,
                 enable_unc: bool = True):
        super().__init__(num_classes, matcher, weight_dict, focal_alpha, losses)
        self.lambda_a = lambda_a
        self.rank_delta = rank_delta
        self.rank_tau = rank_tau
        self.rank_max_pairs = rank_max_pairs
        self.s_clamp = s_clamp
        self.enable_aes = enable_aes
        self.enable_unc = enable_unc
        # Q4-3 ramp-up (034-new-plan.md risk table): the trainer sets this to
        # min(1, epoch/ramp_epochs). At 0 the AU wrap is inert (s_eff = 0 ->
        # exp(0)*r + 0 = r), which also preserves the L_extra sanity check.
        self.unc_weight = 1.0

    # ------------------------------------------------------------------
    # L_ext^AU — overrides the 'tokens' entry of the upstream loss map.
    # ------------------------------------------------------------------
    def loss_tokens(self, outputs, targets_all, outputs_ema, indices, num_boxes):
        assert 'memory' in outputs
        token_pre = outputs['memory']           # raw z map, list of [1,c,h,w]
        token_gt = outputs_ema['memory']        # EMA full-image map, list of [1,c,H,W]
        aes_maps = outputs.get('aes_map')       # list of [1,aes_dim,h,w] or None
        unc_maps = outputs.get('unc_map')       # list of [1,1,h,w] or None

        device = token_pre[0].device
        loss_au = token_pre[0].new_zeros(())

        for i in range(len(token_pre)):
            token_pre_item = token_pre[i]
            token_gt_item = token_gt[i]
            b, c, H, W = token_gt_item.shape
            b, c, h, w = token_pre_item.shape

            # ---- border geometry: verbatim upstream loss_tokens ----
            x_start, y_start, x_end, y_end = targets_all[i]['outpainting'][:]
            x_start = int(x_start); y_start = int(y_start)
            x_end = int(x_end); y_end = int(y_end)
            width = x_end - x_start
            height = y_end - y_start
            dis_new_left = round(0.2 * width)
            dis_new_right = round(0.2 * width)
            dis_new_top = round(0.2 * height)
            dis_new_bottom = round(0.2 * height)
            left_min = min(dis_new_left, x_start)
            right_min = min(dis_new_right, W - x_end)
            top_min = min(dis_new_top, y_start)
            bottom_min = min(dis_new_bottom, H - y_end)

            start_x_ori = x_start - left_min
            end_x_ori = x_end + right_min
            start_y_ori = y_start - top_min
            end_y_ori = y_end + bottom_min

            start_x_pre = dis_new_left - left_min
            end_x_pre = w - dis_new_right + right_min
            start_y_pre = dis_new_top - top_min
            end_y_pre = h - dis_new_bottom + bottom_min

            token_gt_item_part = token_gt_item[:, :, start_y_ori:end_y_ori, start_x_ori:end_x_ori]
            token_pre_item_part = token_pre_item[:, :, start_y_pre:end_y_pre, start_x_pre:end_x_pre]

            mask = torch.ones_like(token_gt_item_part, dtype=torch.bool, device=device)
            b, c, h_real, w_real = token_gt_item_part.shape
            mask[:, :, top_min:h_real - bottom_min, left_min:w_real - right_min] = False
            mask_flat = mask.flatten(2)[0, 0]                     # [N_part]
            # ---- end verbatim geometry ----

            gt_flat = token_gt_item_part.flatten(2)[0].transpose(0, 1)[mask_flat]   # [N,c]
            pre_flat = token_pre_item_part.flatten(2)[0].transpose(0, 1)[mask_flat]  # [N,c]
            if pre_flat.shape[0] == 0:
                continue

            # visual residual per border position (mean over channels)
            r = F.smooth_l1_loss(pre_flat, gt_flat.detach(), reduction='none').mean(dim=1)  # [N]

            # aesthetic residual (only when the head + teacher target exist)
            if (self.enable_aes and self.lambda_a > 0 and aes_maps is not None
                    and 'aes_teacher' in targets_all[i]):
                a_pred_part = aes_maps[i][:, :, start_y_pre:end_y_pre, start_x_pre:end_x_pre]
                a_pred_flat = a_pred_part.flatten(2)[0].transpose(0, 1)[mask_flat]   # [N,aes_dim]

                teacher = targets_all[i]['aes_teacher']            # [aes_dim,g,g]
                teacher = teacher.to(device=device, dtype=token_pre_item.dtype)
                # align teacher grid -> EMA full-image grid, then slice like GT
                teacher_hw = F.interpolate(teacher.unsqueeze(0), size=(H, W),
                                           mode='bilinear', align_corners=False)
                a_gt_part = teacher_hw[:, :, start_y_ori:end_y_ori, start_x_ori:end_x_ori]
                a_gt_flat = a_gt_part.flatten(2)[0].transpose(0, 1)[mask_flat]       # [N,aes_dim]

                r_aes = F.smooth_l1_loss(a_pred_flat, a_gt_flat.detach(),
                                         reduction='none').mean(dim=1)               # [N]
                r = r + self.lambda_a * r_aes

            # heteroscedastic wrap
            if self.enable_unc and unc_maps is not None:
                s_part = unc_maps[i][:, :, start_y_pre:end_y_pre, start_x_pre:end_x_pre]
                s = s_part.flatten(2)[0].transpose(0, 1)[mask_flat].squeeze(-1)       # [N]
                s = torch.clamp(s, -self.s_clamp, self.s_clamp) * self.unc_weight
                loss_au = loss_au + (torch.exp(-s) * r + s).mean()
            else:
                loss_au = loss_au + r.mean()

        return {'loss_tokens': loss_au}

    # ------------------------------------------------------------------
    # L_rank — new loss key.
    # ------------------------------------------------------------------
    def loss_rank(self, outputs, targets_all, outputs_ema, indices, num_boxes):
        # Plan applies L_rank to the FINAL decoder layer only. Aux-layer dicts
        # have no 'memory' key — return a zero there (kept out of weight_dict
        # anyway, see build_q4).
        if 'memory' not in outputs:
            return {'loss_rank': outputs['pred_logits'].new_zeros(())}

        pred_logits = outputs['pred_logits']    # [bs, nq, 1]
        pred_boxes = outputs['pred_boxes']      # [bs, nq, 4]
        device = pred_logits.device
        loss = pred_logits.new_zeros(())
        n_terms = 0

        for i, t in enumerate(targets_all):
            if 'scores' not in t or t['scores'].numel() < 2:
                continue
            mos = t['scores'].flatten().to(device)                 # [n_crops]
            giou = generalized_box_iou(
                box_cxcywh_to_xyxy(pred_boxes[i]),
                box_cxcywh_to_xyxy(t['boxes']))                    # [nq, n_crops]
            best_q = giou.argmax(dim=0)                            # [n_crops]
            p = pred_logits[i, best_q, 0].sigmoid()                # [n_crops]

            diff_m = mos.unsqueeze(1) - mos.unsqueeze(0)           # m_j - m_k
            pair_mask = diff_m > self.rank_delta
            jj, kk = pair_mask.nonzero(as_tuple=True)
            if jj.numel() == 0:
                continue
            if jj.numel() > self.rank_max_pairs:
                sel = torch.randperm(jj.numel(), device=device)[:self.rank_max_pairs]
                jj, kk = jj[sel], kk[sel]

            hinge = torch.clamp(self.rank_tau - (p[jj] - p[kk]), min=0)
            loss = loss + hinge.mean()
            n_terms += 1

        if n_terms > 0:
            loss = loss / n_terms
        return {'loss_rank': loss}

    def get_loss(self, loss, outputs, targets, outputs_ema, indices, num_boxes, **kwargs):
        if loss == 'rank':
            return self.loss_rank(outputs, targets, outputs_ema, indices, num_boxes)
        return super().get_loss(loss, outputs, targets, outputs_ema, indices,
                                num_boxes, **kwargs)
