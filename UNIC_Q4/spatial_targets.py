"""Pixel-edge geometry for the proposed development pilot (not legacy AUFE)."""
import torch
import torch.nn.functional as F


def sample_targets(feature_map, view, source_size, student_hw):
    """Map expanded student stride-32 centers to oriented CLIP patch centers.

    view is already mirrored when the source was flipped. No edge clamping:
    centers outside [7,217] in the 224-square teacher image are ineligible.
    """
    height, width = map(int, student_hw)
    hp, wp = round(height * .2), round(width * .2)
    device = feature_map.device
    view = torch.as_tensor(view, dtype=torch.float32, device=device)
    sh, sw = torch.as_tensor(source_size, device=device)
    yy, xx = torch.meshgrid(torch.arange(height + 2 * hp, device=device),
                            torch.arange(width + 2 * wp, device=device), indexing='ij')
    source_x = view[0] + (xx - wp + .5) / width * (view[2] - view[0])
    source_y = view[1] + (yy - hp + .5) / height * (view[3] - view[1])
    tx, ty = source_x / sw * 224, source_y / sh * 224
    valid = (tx >= 7) & (tx <= 217) & (ty >= 7) & (ty <= 217)
    grid = torch.stack(((tx - 7) / 210 * 2 - 1, (ty - 7) / 210 * 2 - 1), -1)
    sampled = F.grid_sample(feature_map[None].float(), grid[None],
                            mode='bilinear', padding_mode='zeros', align_corners=True)[0]
    visible = (xx >= wp) & (xx < wp + width) & (yy >= hp) & (yy < hp + height)
    return sampled, valid & visible, valid & ~visible


def spatial_loss(maps, targets, arm, seed, epoch):
    """Equal counts for V/O; RNG never changes model or augmentation RNG."""
    losses, counts = [], []
    for prediction, target in zip(maps, targets):
        if prediction.shape[1:] != target['clip_target'].shape:
            raise ValueError('Student/teacher grid mismatch')
        vi = target['valid_visible'].flatten().nonzero().flatten()
        oi = target['valid_outside'].flatten().nonzero().flatten()
        k = min(64, len(vi), len(oi))
        counts.append([len(vi), len(oi), k])
        if k == 0 or arm in ('U', 'A'):
            losses.append(prediction.sum() * 0)
            continue
        generator = torch.Generator(device='cpu').manual_seed(
            seed * 1000000007 + epoch * 1000003 + int(target['sample_key']))
        # Draw both regions in every arm, in the same order.
        selected_v = vi[torch.randperm(len(vi), generator=generator)[:k].to(vi.device)]
        selected_o = oi[torch.randperm(len(oi), generator=generator)[:k].to(oi.device)]
        chosen = selected_v if arm == 'V' else selected_o
        pred = prediction[0].flatten(1)[:, chosen]
        truth = target['clip_target'].flatten(1)[:, chosen]
        losses.append(F.smooth_l1_loss(pred, truth))
    return torch.stack(losses).mean(), counts
