"""Proposed all-token adapter; upstream composition/EMA feature path retained.

The outpainting/decoder geometry follows UNIC/models/transformer.py (Apache-2.0).
This is a development implementation, not evidence of a trained improvement.
"""
import torch
from torch import nn
from . import path_setup  # noqa: F401
from models.transformer import Transformer
from util.misc import NestedTensor


class SpatialHead(nn.Module):
    def __init__(self, channels=256, target_dim=32):
        super().__init__()
        self.project = nn.Linear(channels, target_dim)
        self.fuse = nn.Linear(channels + target_dim, channels)
        with torch.no_grad():
            self.fuse.weight.zero_()
            self.fuse.weight[:, :channels].copy_(torch.eye(channels))
            self.fuse.bias.zero_()

    def forward(self, tokens):
        projected = self.project(tokens)
        return self.fuse(torch.cat((tokens, projected), -1)), projected


class TransformerSpatial(Transformer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.spatial = SpatialHead(self.d_model)

    def forward(self, src, mask, query_embed, pos_embed, part, label_class):
        if not part:
            return super().forward(src, mask, query_embed, pos_embed, part, label_class)
        bs, channels, height, width = src.shape
        src = src.flatten(2).permute(2, 0, 1)
        pos = pos_embed.flatten(2).permute(2, 0, 1)
        queries = query_embed.unsqueeze(1)
        memory = self.encoder(src, src_key_padding_mask=mask.flatten(1), pos=pos)
        memory = memory.permute(1, 2, 0).reshape(bs, channels, height, width)
        states, refs, fused_maps, raw_maps, projected_maps, dummy_maps = [], [], [], [], [], []
        for i in range(bs):
            h = int((~mask[i, :, 0]).sum())
            w = int((~mask[i, 0, :]).sum())
            hp, wp = round(h * .2), round(w * .2)
            if min(hp, wp) < 1:
                raise ValueError('UNIC outpainting requires nonzero feature padding')
            hh, ww = h + 2 * hp, w + 2 * wp
            full = memory.new_zeros((1, channels, hh, ww))
            full[:, :, hp:hp+h, wp:wp+w] = memory[i:i+1, :, :h, :w]
            border = torch.ones((1, hh, ww), dtype=torch.bool, device=src.device)
            border[:, hp:hp+h, wp:wp+w] = False
            position = self.position_embedding(NestedTensor(full, torch.zeros_like(border)))
            position = position.flatten(2).permute(2, 0, 1)
            border = border.flatten()
            raw = full.flatten(2).permute(2, 0, 1)
            predicted = self.pretext_neck(self.mask_token.expand(int(border.sum()), 1, -1),
                                         raw[~border], query_pos=position[border],
                                         pos=position[~border])
            raw = raw.clone()
            raw[border] = predicted
            # A/V/O share exactly this active path, across BOTH regions.
            fused, projected = self.spatial(raw)
            hs, ref = self.decoder(torch.zeros_like(queries), fused, pos=position, query_pos=queries)
            states.append(hs)
            refs.append(ref)
            raw_maps.append(raw.permute(1, 2, 0).reshape(1, channels, hh, ww))
            fused_maps.append(fused.permute(1, 2, 0).reshape(1, channels, hh, ww))
            projected_maps.append(projected.permute(1, 2, 0).reshape(1, 32, hh, ww))
            dummy_maps.append(raw.new_zeros(1, 1, hh, ww))
        return (torch.cat(states, 1), torch.cat(refs, 0), fused_maps, raw_maps,
                projected_maps, dummy_maps)
