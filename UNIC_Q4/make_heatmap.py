"""make_heatmap.py — qualitative s_i uncertainty heatmaps (paper 034 / C-005).

Produces the "s_i heatmaps overlaid on extrapolated borders" figure that
paper/main.tex lists as a pending measurement (\\TODO in Sec. Caveats and in
Future work). It is a pure INFERENCE + rendering pass: no training, no loss,
no metric — it only reads a trained checkpoint and visualises the uncertainty
head output.

This module ABSORBS the earlier visualize_q4.py (deleted 2026-07-24). That one
drew three separate panels — input, predicted crop on a margined canvas, and a
bare s_i grid — and deliberately declined to register the grid onto the image.
Here the crop box and the s_i field share ONE canvas, which is the whole point:
the predicted crop is normalised to the init view, so when it extends past the
image border it extends INTO the extrapolated ring, and the reader can see
directly whether the crop is reaching into a high- or low-uncertainty region.

What it draws, per test image (one panel):
  * the init-view (inner, known) image in the centre;
  * the s_i value on the 20%-per-side extrapolated border RING as a colormap
    overlay (the inner region is s_i = 0 by construction of the outpaint grid,
    so it is left un-heated and shows the image cleanly);
  * the top-1 predicted crop box (red), in the same coordinate frame, and the
    init-view border (grey dashed) — a red box outside the grey one is an
    unbounded crop reaching into extrapolated territory;
  * a colorbar in the raw s_i units.

Geometry (must match transformer_q4.py exactly):
  the outpaint grid is [h + 2*hpad, w + 2*wpad] with hpad = round(0.2*h),
  wpad = round(0.2*w), h/w the valid FEATURE dims. s_i is nonzero only on the
  border ring (the mask_outpaint==True tokens); the inner rectangle
  [hpad:hpad+h, wpad:wpad+w] holds the known features and is s_i = 0.

Runnable both on Modal (see modal_apps/034-q4/modal_app.py::heatmap) and
locally if a checkpoint + GAICD are on disk:

  python -m UNIC_Q4.make_heatmap --outpainting --outside_ratio \
      --coco_path <GAICD_ROOT> --enable_aes 1 --enable_unc 1 \
      --resume out/R3/checkpoint.pth --hm_out_dir out/R3/heatmaps \
      --num_images 8

Requires enable_unc=1 in the resumed run (R2/R3/R4); on an R0/R1 checkpoint
s_i is identically 0 and the script says so instead of drawing a blank ring.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, SequentialSampler

import matplotlib
matplotlib.use("Agg")  # headless: Modal container / CI have no display
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib import cm

from . import path_setup  # noqa: F401  — must precede upstream imports
import util.misc as utils
from datasets import build_dataset
from util.box_ops import box_cxcywh_to_xyxy

from .conditional_detr_q4 import build_q4
from .train_q4 import get_args_parser

# ImageNet stats used by the val transform (UNIC/datasets/coco.py:225).
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def get_heatmap_args_parser():
    """Model/dataset args inherited from train_q4 (so build_q4 + build_dataset
    behave identically) + heatmap-only flags."""
    parent = get_args_parser()
    parser = argparse.ArgumentParser("AUFE-Q4 s_i heatmap", parents=[parent],
                                     add_help=False)
    parser.add_argument("--hm_out_dir", default="heatmaps",
                        help="where PNGs + montage are written")
    parser.add_argument("--num_images", default=8, type=int,
                        help="how many test images to visualise (from the start)")
    parser.add_argument("--alpha", default=0.55, type=float,
                        help="max overlay opacity of the heat on the border ring")
    parser.add_argument("--cmap", default="inferno",
                        help="matplotlib colormap for s_i")
    parser.add_argument("--disp_width", default=640, type=int,
                        help="display width (px) the outpaint grid is scaled to")
    parser.add_argument("--no_box", action="store_true",
                        help="omit the predicted-crop overlay, leaving only the "
                             "s_i ring (diagnostic view)")
    parser.add_argument("--paper_mode", action="store_true",
                        help="drop in-image titles: the LaTeX caption carries "
                             "that text, and the internal run name (R3) would "
                             "contradict the paper's config name (AUFE)")
    parser.add_argument("--pct_lo", default=2.0, type=float,
                        help="low percentile of ring s_i mapped to colormap min")
    parser.add_argument("--pct_hi", default=98.0, type=float,
                        help="high percentile of ring s_i mapped to colormap max")
    return parser


def _recover_inner(total: int):
    """Invert total = dim + 2*round(0.2*dim) for the feature dim + its pad.

    transformer_q4 builds the outpaint grid with hpad = round(h*0.2); real
    data always yields an exact solution, but we return the closest match as a
    defensive fallback."""
    best_dim, best_pad, best_err = None, None, None
    for dim in range(1, total + 1):
        pad = round(dim * 0.2)
        err = abs(dim + 2 * pad - total)
        if best_err is None or err < best_err:
            best_dim, best_pad, best_err = dim, pad, err
        if err == 0:
            break
    return best_dim, best_pad


def _denorm_initview(samples, index: int = 0):
    """Recover the un-normalised init-view image [h_img, w_img, 3] in [0,1]."""
    mask = samples.mask[index]                    # [Himg, Wimg] True = padded
    h_img = int((~mask[:, 0]).sum().item())
    w_img = int((~mask[0, :]).sum().item())
    img = samples.tensors[index, :, :h_img, :w_img].detach().cpu().numpy()
    img = np.transpose(img, (1, 2, 0))            # [h, w, 3]
    img = img * _STD + _MEAN
    return np.clip(img, 0.0, 1.0)


def _composite(img01, s_map, args):
    """Overlay s_map (outpaint grid Hg x Wg) onto the init-view image.

    Returns (rgb display image in [0,1], s_lo, s_hi) where s_lo/s_hi are the
    raw s_i values mapped to the colormap endpoints (for the colorbar)."""
    Hg, Wg = s_map.shape
    h_feat, hpad = _recover_inner(Hg)
    w_feat, wpad = _recover_inner(Wg)

    # ring = everything outside the inner (known) rectangle.
    ring = np.ones((Hg, Wg), dtype=bool)
    ring[hpad:hpad + h_feat, wpad:wpad + w_feat] = False
    ring_vals = s_map[ring]
    if ring_vals.size == 0 or float(np.ptp(ring_vals)) == 0.0:
        s_lo, s_hi = float(s_map.min()), float(s_map.max())
    else:
        s_lo = float(np.percentile(ring_vals, args.pct_lo))
        s_hi = float(np.percentile(ring_vals, args.pct_hi))
    if s_hi <= s_lo:
        s_hi = s_lo + 1e-6

    s_norm = np.clip((s_map - s_lo) / (s_hi - s_lo), 0.0, 1.0)
    alpha_map = args.alpha * s_norm
    alpha_map[hpad:hpad + h_feat, wpad:wpad + w_feat] = 0.0   # never heat the known centre

    # display canvas proportional to the outpaint grid
    import cv2
    scale = args.disp_width / float(Wg)
    Dw = int(round(Wg * scale))
    Dh = int(round(Hg * scale))
    r0, r1 = int(round(hpad * scale)), int(round((hpad + h_feat) * scale))
    c0, c1 = int(round(wpad * scale)), int(round((wpad + w_feat) * scale))

    canvas = np.full((Dh, Dw, 3), 0.90, dtype=np.float32)     # neutral grey border bed
    inner_h, inner_w = max(r1 - r0, 1), max(c1 - c0, 1)
    img_resized = cv2.resize((img01 * 255).astype(np.uint8), (inner_w, inner_h),
                             interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    canvas[r0:r0 + inner_h, c0:c0 + inner_w] = img_resized

    heat = plt.get_cmap(args.cmap)(s_norm)[..., :3].astype(np.float32)  # [Hg,Wg,3]
    heat_disp = cv2.resize(heat, (Dw, Dh), interpolation=cv2.INTER_LINEAR)
    a_disp = cv2.resize(alpha_map, (Dw, Dh), interpolation=cv2.INTER_LINEAR)[..., None]
    out = canvas * (1.0 - a_disp) + heat_disp * a_disp
    # geom lets the caller map init-view-normalised coords (the frame the
    # predicted box lives in) onto this canvas: nx,ny in [0,1] -> inner rect.
    geom = {"r0": r0, "c0": c0, "inner_h": inner_h, "inner_w": inner_w,
            "Dh": Dh, "Dw": Dw}
    return np.clip(out, 0.0, 1.0), s_lo, s_hi, geom


def _draw_boxes(ax, geom, box_xyxy):
    """Draw the real image border (grey dashed) and the top-1 predicted crop
    (red) on the composite canvas.

    COORDINATE FRAME — verified against the upstream code, and easy to get
    backwards: pred_boxes are normalised to the OUTPAINTED CANVAS, not to the
    image. datasets/transforms.py:180-185 offsets boxes by outpaint_w/h and
    divides by (w + 2*outpaint_w), and PostProcess
    (models/conditional_detr.py:576-577) undoes that with a NEGATIVE
    small_sign origin. Since transforms.py:176-177 uses
    outpaint = round(0.2*feature_dim)*32 — the same 20%-per-side rule
    transformer_q4.py applies on the feature grid — the canvas we composite on
    IS that frame, so box coords map onto the FULL canvas (Dw, Dh).

    Mapping them onto the inner rectangle instead (the obvious-looking but
    wrong reading) shrinks every box by ~0.71 and hides the fact that the
    predicted crop reaches past the image border, which is the whole point of
    unbounded composition."""
    r0, c0 = geom["r0"], geom["c0"]
    ih, iw = geom["inner_h"], geom["inner_w"]
    ax.add_patch(Rectangle((c0, r0), iw, ih, fill=False,
                           edgecolor="#8a8a8a", linewidth=1.0, linestyle="--"))
    if box_xyxy is None:
        return
    Dh, Dw = geom["Dh"], geom["Dw"]
    x0, y0, x1, y1 = box_xyxy
    px0, px1 = x0 * Dw, x1 * Dw
    py0, py1 = y0 * Dh, y1 * Dh
    ax.add_patch(Rectangle((px0, py0), px1 - px0, py1 - py0, fill=False,
                           edgecolor="#ff2d2d", linewidth=2.0))


def _save_panel(rgb, s_lo, s_hi, title, cmap, path, show_title=True,
                geom=None, box_xyxy=None):
    fig, ax = plt.subplots(figsize=(rgb.shape[1] / 100.0, rgb.shape[0] / 100.0 + 0.4))
    ax.imshow(rgb)
    if geom is not None:
        _draw_boxes(ax, geom, box_xyxy)
    if show_title:
        ax.set_title(title, fontsize=9)
    ax.axis("off")
    sm = cm.ScalarMappable(norm=Normalize(vmin=s_lo, vmax=s_hi),
                           cmap=plt.get_cmap(cmap))
    sm.set_array([])
    fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02, label=r"$s_i$ (log-variance)")
    fig.tight_layout()
    fig.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(args):
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    out_dir = Path(args.hm_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not int(args.enable_unc):
        print("[heatmap] WARNING: --enable_unc 0 — s_i is identically 0 on this "
              "run (R0/R1). Use an R2/R3/R4 checkpoint to see a real ring.")

    model, _, _ = build_q4(args)
    model.to(device).eval()

    assert args.resume, "--resume <checkpoint.pth> is required"
    ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    print(f"[heatmap] loaded {args.resume} (epoch {ckpt.get('epoch', '?')}); "
          f"missing={len(missing)} unexpected={len(unexpected)}")

    dataset_val = build_dataset(image_set="val", args=args)
    loader = DataLoader(dataset_val, batch_size=1, sampler=SequentialSampler(dataset_val),
                        drop_last=False, collate_fn=utils.collate_fn,
                        num_workers=args.num_workers)

    panels, saved = [], []
    with torch.no_grad():
        for samples, _samples_all, targets in loader:
            if len(saved) >= args.num_images:
                break
            samples = samples.to(device)
            outputs = model(samples, True, "soft")
            unc_list = outputs["unc_map"]                 # list of [1,1,Hg,Wg]
            s_map = unc_list[0].squeeze().detach().cpu().numpy()  # [Hg, Wg]

            img01 = _denorm_initview(samples, 0)
            rgb, s_lo, s_hi, geom = _composite(img01, s_map, args)

            # top-1 predicted crop (K=1, the convention Acc_K/N itself uses).
            # Already in outpaint-canvas units — see _draw_boxes for why no
            # rescaling is applied here.
            box_xyxy = None
            if not args.no_box:
                prob = outputs["pred_logits"][0].sigmoid().squeeze(-1)   # [nq]
                best = int(prob.argmax().item())
                box_xyxy = box_cxcywh_to_xyxy(
                    outputs["pred_boxes"][0, best].unsqueeze(0))[0].tolist()

            image_id = int(targets[0]["image_id"][0].item())
            title = f"img {image_id}  ·  s_i∈[{s_lo:.3f}, {s_hi:.3f}]  (run {out_dir.name})"
            path = out_dir / f"{image_id}_heatmap.png"
            _save_panel(rgb, s_lo, s_hi, title, args.cmap, path,
                        show_title=not args.paper_mode,
                        geom=geom, box_xyxy=box_xyxy)
            panels.append((rgb, s_lo, s_hi, image_id, geom, box_xyxy))
            saved.append(str(path))
            # Report how far the crop escapes the image border, in canvas
            # units: the inner rectangle spans [c0/Dw, (c0+iw)/Dw] etc., so a
            # negative margin means the crop reached into extrapolated space.
            if box_xyxy is None:
                esc = "no box"
            else:
                lo_x, hi_x = geom["c0"] / geom["Dw"], (geom["c0"] + geom["inner_w"]) / geom["Dw"]
                lo_y, hi_y = geom["r0"] / geom["Dh"], (geom["r0"] + geom["inner_h"]) / geom["Dh"]
                out_px = [lo_x - box_xyxy[0], lo_y - box_xyxy[1],
                          box_xyxy[2] - hi_x, box_xyxy[3] - hi_y]
                esc = ("outside border by L/T/R/B = "
                       + "/".join(f"{v:+.3f}" for v in out_px))
            print(f"[heatmap] {path}  (s_i ring {s_lo:.3f}..{s_hi:.3f}; {esc})")

    # paper-ready montage of the first few panels
    if panels:
        k = min(len(panels), 6)
        cols = min(k, 3)
        rows = (k + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 3.2))
        axes = np.atleast_1d(axes).ravel()
        for i in range(rows * cols):
            axes[i].axis("off")
        for i in range(k):
            rgb, s_lo, s_hi, image_id, geom, box_xyxy = panels[i]
            axes[i].imshow(rgb)
            _draw_boxes(axes[i], geom, box_xyxy)
            if not args.paper_mode:
                axes[i].set_title(f"img {image_id}", fontsize=8)
        if not args.paper_mode:
            fig.suptitle(r"Uncertainty $s_i$ on extrapolated borders — "
                         f"run {out_dir.name}", fontsize=11)
        fig.tight_layout()
        montage = out_dir / "montage.png"
        fig.savefig(str(montage), dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(montage))
        print(f"[heatmap] montage -> {montage}")

    print(f"[heatmap] wrote {len(saved)} file(s) to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("AUFE-Q4 s_i heatmap",
                                     parents=[get_heatmap_args_parser()])
    main(parser.parse_args())
