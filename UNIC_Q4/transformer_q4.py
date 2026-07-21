"""TransformerQ4 — subclass of UNIC's Transformer with the AUFE insertion.

The part=True (outpainting/training-view) branch below is a faithful copy of
UNIC/models/transformer.py::Transformer.forward lines 107-172, with ONE
insertion point marked "== AUFE Q4 ==". Everything else is byte-for-byte the
same logic; the part=False (EMA/full-image) branch is delegated to the
upstream implementation via super().forward.

What changes vs upstream:
  upstream: latent_pred (z_i) is written into the outpaint memory and that
            memory goes both (a) into the decoder and (b) out as
            outputs['memory'] for L_extra.
  Q4      : z_i additionally passes through AUFEHeads -> (u_i, a_i, s_i).
            * u_i (gated+fused) is what the DECODER sees.
            * the RAW z_i map is kept separately for the AU loss
              (the loss formula compares z_i, not u_i, against sg(z_out)).
            * a_i and s_i are exported as small per-sample maps on the same
              outpaint grid so the criterion can slice them with exactly the
              same border geometry as loss_tokens.

Returns per forward (part=True):
  hs_list, references_list, memory_outpaint_list (decoder-input memory, = upstream contract),
  memory_raw_list  (z_i-filled memory, upstream semantic of 'memory'),
  aes_map_list     ([1, aes_dim, h+2p, w+2p] per sample),
  unc_map_list     ([1, 1,       h+2p, w+2p] per sample)
"""
import torch
from torch import nn

from . import path_setup  # noqa: F401  (must run before upstream imports)
from models.transformer import Transformer
from util.misc import NestedTensor

from .aufe_heads import AUFEHeads


class TransformerQ4(Transformer):
    def __init__(self, *args, aes_dim: int = 32, enable_aes: bool = True,
                 enable_unc: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        # AUFEHeads has its own careful init; created after super() so the
        # upstream _reset_parameters() xavier pass cannot clobber it.
        self.aufe = AUFEHeads(d_model=self.d_model, aes_dim=aes_dim,
                              enable_aes=enable_aes, enable_unc=enable_unc)

    def forward(self, src, mask, query_embed, pos_embed, part, label_class):
        if not part:
            # EMA / full-image branch: unchanged upstream behaviour.
            return super().forward(src, mask, query_embed, pos_embed, part, label_class)

        # ---- begin faithful copy of upstream part=True branch ----
        bs, c, H, W = src.shape
        src = src.flatten(2).permute(2, 0, 1)
        pos_embed = pos_embed.flatten(2).permute(2, 0, 1)
        query_embed = query_embed.unsqueeze(1).repeat(1, 1, 1)
        mask = mask.flatten(1)

        tgt = torch.zeros_like(query_embed)

        memory = self.encoder(src, src_key_padding_mask=mask, pos=pos_embed)
        memory = memory.permute(1, 2, 0).reshape(bs, c, H, W)
        mask = mask.reshape(bs, H, W)

        hs_list = []
        references_list = []
        memory_outpaint_list = []
        memory_raw_list = []
        aes_map_list = []
        unc_map_list = []

        for bs_index in range(memory.shape[0]):
            w = int(W - mask[bs_index].int()[0, :].sum(0))
            h = int(H - mask[bs_index].int()[:, 0].sum(0))
            index_memory = memory[bs_index:(bs_index + 1), :, :h, :w]

            h_pad = round(h * 0.2)
            w_pad = round(w * 0.2)
            index_memory_outpaint = torch.zeros((1, c, h + h_pad * 2, w + w_pad * 2),
                                                dtype=memory.dtype, device=memory.device)
            index_memory_outpaint[:, :, h_pad:-h_pad, w_pad:-w_pad] = index_memory

            mask_outpaint = torch.zeros((1, h + h_pad * 2, w + w_pad * 2),
                                        dtype=torch.bool, device=memory.device)
            position_outpainting = self.position_embedding(
                NestedTensor(index_memory_outpaint, mask_outpaint))
            mask_outpaint[:, :, :] = True
            mask_outpaint[:, h_pad:-h_pad, w_pad:-w_pad] = False

            position_outpainting = position_outpainting.flatten(2).permute(2, 0, 1)
            mask_outpaint = mask_outpaint.flatten(1)
            index_memory_outpaint = index_memory_outpaint.flatten(2).permute(2, 0, 1)

            pos_embed_masked = position_outpainting[mask_outpaint[0]]
            pos_embed_unmasked = position_outpainting[~mask_outpaint[0]]

            x_masked = self.mask_token.expand(pos_embed_masked.shape[0], 1, -1)
            latent_pred = self.pretext_neck(x_masked,
                                            index_memory_outpaint[~mask_outpaint[0]],
                                            query_pos=pos_embed_masked,
                                            pos=pos_embed_unmasked)

            # ================== AUFE Q4 insertion ==================
            # latent_pred == z_i, shape [n_border_tokens, 1, c]
            u_pred, a_pred, s_pred = self.aufe(latent_pred)

            # (a) raw z map — upstream semantics of outputs['memory'],
            #     consumed by the AU token loss.
            memory_raw = index_memory_outpaint.clone()
            memory_raw[mask_outpaint[0]] = latent_pred

            # (b) decoder input — border tokens replaced by fused u_i.
            index_memory_outpaint[mask_outpaint[0]] = u_pred

            # (c) aesthetic / uncertainty maps on the same outpaint grid.
            n_all = index_memory_outpaint.shape[0]
            aes_map = latent_pred.new_zeros((n_all, 1, a_pred.shape[-1]))
            aes_map[mask_outpaint[0]] = a_pred
            unc_map = latent_pred.new_zeros((n_all, 1, 1))
            unc_map[mask_outpaint[0]] = s_pred
            # =======================================================

            hs, references = self.decoder(tgt, index_memory_outpaint,
                                          pos=position_outpainting, query_pos=query_embed)

            hs_list.append(hs)
            references_list.append(references)
            index_memory_outpaint = index_memory_outpaint.permute(1, 2, 0).reshape(
                1, c, h + h_pad * 2, w + w_pad * 2)
            memory_outpaint_list.append(index_memory_outpaint)

            memory_raw = memory_raw.permute(1, 2, 0).reshape(
                1, c, h + h_pad * 2, w + w_pad * 2)
            memory_raw_list.append(memory_raw)
            aes_map_list.append(aes_map.permute(1, 2, 0).reshape(
                1, a_pred.shape[-1], h + h_pad * 2, w + w_pad * 2))
            unc_map_list.append(unc_map.permute(1, 2, 0).reshape(
                1, 1, h + h_pad * 2, w + w_pad * 2))

        hs_list = torch.cat(hs_list, dim=1)
        references_list = torch.cat(references_list, dim=0)
        # ---- end faithful copy ----

        return (hs_list, references_list, memory_outpaint_list,
                memory_raw_list, aes_map_list, unc_map_list)


def build_transformer_q4(args):
    """Mirror of upstream build_transformer with the Q4 class + flags."""
    return TransformerQ4(
        d_model=args.hidden_dim,
        dropout=args.dropout,
        nhead=args.nheads,
        num_queries=args.num_queries,
        dim_feedforward=args.dim_feedforward,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        normalize_before=args.pre_norm,
        return_intermediate_dec=True,
        aes_dim=args.aes_dim,
        enable_aes=args.enable_aes,
        enable_unc=args.enable_unc,
    )
