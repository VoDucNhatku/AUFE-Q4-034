"""UNIC sine positions with integer prefix sums for deterministic CUDA mode.

Adapted from UNIC/models/position_encoding.py, Apache-2.0 (Microsoft/Facebook).
Boolean-mask prefix counts are integral, so casting after the sum preserves the
original float32 positions for these image sizes without CUDA floating cumsum.
"""
import torch
from . import path_setup  # noqa: F401
from models.position_encoding import PositionEmbeddingSine


class IntegerSinePosition(PositionEmbeddingSine):
    def forward(self, tensor_list):
        mask = tensor_list.mask
        if mask is None:
            raise ValueError('Position embedding requires an image mask')
        not_mask = ~mask
        y = not_mask.cumsum(1, dtype=torch.int64).float()
        x = not_mask.cumsum(2, dtype=torch.int64).float()
        if self.normalize:
            y = y / (y[:, -1:, :] + 1e-6) * self.scale
            x = x / (x[:, :, -1:] + 1e-6) * self.scale
        dim = torch.arange(self.num_pos_feats, dtype=torch.float32, device=mask.device)
        dim = self.temperature ** (2 * (dim // 2) / self.num_pos_feats)
        px, py = x[:, :, :, None] / dim, y[:, :, :, None] / dim
        px = torch.stack((px[:, :, :, 0::2].sin(), px[:, :, :, 1::2].cos()), dim=4).flatten(3)
        py = torch.stack((py[:, :, :, 0::2].sin(), py[:, :, :, 1::2].cos()), dim=4).flatten(3)
        return torch.cat((py, px), dim=3).permute(0, 3, 1, 2)
