"""precompute_teacher.py — offline aesthetic-teacher maps A_out (plan §3.2/§4).

Teacher = LAION aesthetic predictor (verified fallback of 034-new-plan.md
checklist item 1: VEN of paper 008 has no public code):
  CLIP ViT-L/14 (openai/clip-vit-large-patch14, HF)          [cited - verified]
  + LAION head sac+logos+ava1-l14-linearMSE.pth (MLP
    768 -> 1024 -> 128 -> 64 -> 16 -> 1)                     [cited - verified]

Per-image pipeline (all [design] choices are ours, mirroring VEN layer-23 of
paper 008 which used an INTERMEDIATE teacher layer, 14x14x512 -> 32-dim):
  1. full image I -> CLIP vision tower at 224px -> patch tokens
     [256, 1024] on a 16x16 grid (CLS dropped).
  2. visual_projection (1024->768) applied PER PATCH, then L2-normalize —
     the same preprocessing the LAION head expects for the pooled embedding.
     Running the head per patch is the standard "dense CLIP" trick and is
     off-distribution for the head: [design - can thuc nghiem].
  3. LAION MLP layers 0..4 -> intermediate 64-dim activation per patch
     (the deepest layer that is still a feature map, analogous to VEN L23).
  4. PCA 64 -> aes_dim (default 32), fit ONCE on --pca_sample training images
     and frozen to <out_dir>/aes_pca.npz. Deterministic across accounts/runs.
  5. save <out_dir>/<image_id>.npy  float32 [aes_dim, 16, 16].

The .npy grid is bilinearly aligned to each sample's EMA token grid at train
time inside SetCriterionQ4.loss_tokens (plan checklist item 3).

Usage:
  python -m UNIC_Q4.precompute_teacher \
      --ann_file GAIC2/annotations/instances_train.json \
      --img_dir  GAIC2/images/train \
      --out_dir  precomputed/aes
"""
import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

HEAD_URL = ("https://github.com/christophschuhmann/improved-aesthetic-predictor/"
            "raw/main/sac%2Blogos%2Bava1-l14-linearMSE.pth")
CLIP_NAME = "openai/clip-vit-large-patch14"


def build_laion_head():
    """Exact layer stack of the LAION improved-aesthetic-predictor repo.
    Loaded with strict=True below, so any layout mismatch fails loudly
    instead of silently producing garbage targets."""
    return nn.Sequential(
        nn.Linear(768, 1024),
        nn.Dropout(0.2),
        nn.Linear(1024, 128),
        nn.Dropout(0.2),
        nn.Linear(128, 64),
        nn.Dropout(0.1),
        nn.Linear(64, 16),
        nn.Linear(16, 1),
    )


def load_head(head_path: Path):
    if not head_path.exists():
        head_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[teacher] downloading LAION head -> {head_path}")
        urllib.request.urlretrieve(HEAD_URL, str(head_path))
    head = build_laion_head()
    # external download -> weights_only=True (plain tensor state dict, no pickle exec)
    state = torch.load(str(head_path), map_location='cpu', weights_only=True)
    # repo saves either the bare Sequential state or an MLP wrapper with
    # 'layers.' prefix — normalise, then load STRICTLY.
    if any(k.startswith('layers.') for k in state.keys()):
        state = {k[len('layers.'):]: v for k, v in state.items()}
    head.load_state_dict(state, strict=True)
    head.eval()
    return head


@torch.no_grad()
def patch_features_64(clip_model, processor, head, pil_images, device):
    """Full images -> per-patch 64-dim aesthetic activations [B, 256, 64]
    + the 16x16 grid side length."""
    inputs = processor(images=pil_images, return_tensors="pt").to(device)
    vision_out = clip_model.vision_model(pixel_values=inputs['pixel_values'])
    tokens = vision_out.last_hidden_state[:, 1:, :]           # drop CLS -> [B,256,1024]
    tokens = clip_model.vision_model.post_layernorm(tokens)
    tokens = clip_model.visual_projection(tokens)             # [B,256,768]
    tokens = tokens / tokens.norm(dim=-1, keepdim=True)       # L2 per patch
    feat64 = head[:5](tokens)                                 # layers 0..4 -> [B,256,64]
    grid = int(feat64.shape[1] ** 0.5)
    return feat64, grid


def fit_pca(feats: np.ndarray, out_dim: int):
    """feats [N, 64] -> (mean [64], components [out_dim, 64]) via SVD."""
    mean = feats.mean(axis=0)
    centered = feats - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return mean.astype(np.float32), vt[:out_dim].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann_file', required=True)
    ap.add_argument('--img_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--head_path', default='')
    ap.add_argument('--aes_dim', default=32, type=int)
    ap.add_argument('--batch_size', default=16, type=int)
    ap.add_argument('--pca_sample', default=200, type=int,
                    help='#images whose patches fit the frozen PCA')
    ap.add_argument('--limit', default=0, type=int, help='subset pilots; 0 = all')
    ap.add_argument('--device', default=None)
    args = ap.parse_args()

    from transformers import CLIPModel, CLIPImageProcessor  # heavy import kept local

    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    head_path = Path(args.head_path) if args.head_path else out_dir / 'laion_head.pth'

    print(f"[teacher] loading {CLIP_NAME} on {device}")
    clip_model = CLIPModel.from_pretrained(CLIP_NAME).to(device).eval()
    processor = CLIPImageProcessor.from_pretrained(CLIP_NAME)
    head = load_head(head_path).to(device)

    with open(args.ann_file) as f:
        images = json.load(f)['images']
    if args.limit:
        images = images[:args.limit]
    img_dir = Path(args.img_dir)
    print(f"[teacher] {len(images)} images")

    def batches(seq, n):
        for i in range(0, len(seq), n):
            yield seq[i:i + n]

    # ---- pass 1: fit or reuse the frozen PCA ----
    pca_file = out_dir / 'aes_pca.npz'
    if pca_file.exists():
        z = np.load(str(pca_file))
        mean, comps = z['mean'], z['components']
        print(f"[teacher] reusing frozen PCA {pca_file}")
    else:
        sample = images[:min(args.pca_sample, len(images))]
        buf = []
        for chunk in batches(sample, args.batch_size):
            pils = [Image.open(img_dir / im['file_name']).convert('RGB') for im in chunk]
            f64, _ = patch_features_64(clip_model, processor, head, pils, device)
            buf.append(f64.reshape(-1, 64).cpu().numpy())
        mean, comps = fit_pca(np.concatenate(buf, axis=0), args.aes_dim)
        np.savez(str(pca_file), mean=mean, components=comps)
        print(f"[teacher] PCA fit on {len(sample)} images -> {pca_file}")

    mean_t = torch.from_numpy(mean).to(device)
    comps_t = torch.from_numpy(comps).to(device)          # [aes_dim, 64]

    # ---- pass 2: export per-image maps ----
    done = skipped = 0
    for chunk in batches(images, args.batch_size):
        todo = [im for im in chunk if not (out_dir / f"{im['id']}.npy").exists()]
        skipped += len(chunk) - len(todo)
        if not todo:
            continue
        pils = [Image.open(img_dir / im['file_name']).convert('RGB') for im in todo]
        f64, grid = patch_features_64(clip_model, processor, head, pils, device)
        proj = (f64 - mean_t) @ comps_t.T                  # [B,256,aes_dim]
        maps = proj.permute(0, 2, 1).reshape(len(todo), -1, grid, grid)
        for im, m in zip(todo, maps):
            np.save(str(out_dir / f"{im['id']}.npy"),
                    m.cpu().numpy().astype(np.float32))
        done += len(todo)
        if done % 500 < args.batch_size:
            print(f"[teacher] {done} written, {skipped} already existed")

    print(f"[teacher] DONE: {done} new, {skipped} existing, dir={out_dir}")


if __name__ == '__main__':
    main()
