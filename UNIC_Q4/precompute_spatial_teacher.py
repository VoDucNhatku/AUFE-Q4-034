"""Frozen contextual CLIP patch targets, fitted only after development exclusion."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from .spatial_data import save_json, sha256


def atomic_torch_save(value, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def precompute(manifest_path, output, revision, device='cuda'):
    from transformers import CLIPVisionModel, CLIPImageProcessor
    from sklearn.decomposition import PCA
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('Supply the resolved immutable Hugging Face revision SHA')
    manifest = json.loads(Path(manifest_path).read_text())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / 'teacher.json'
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text())
        if meta['manifest_sha256'] != sha256(manifest_path) or meta['revision'] != revision:
            raise ValueError('Existing teacher cache belongs to a different data/model revision')
        for name, digest in meta['files'].items():
            if sha256(output / name) != digest:
                raise ValueError(f'Corrupt teacher artifact: {name}')
        print('Verified existing complete teacher cache')
        return
    model_name = 'openai/clip-vit-large-patch14'
    processor = CLIPImageProcessor.from_pretrained(model_name, revision=revision)
    model = CLIPVisionModel.from_pretrained(model_name, revision=revision).to(device).eval()
    model.requires_grad_(False)
    # Hash actual loaded tensors, rather than trusting the model name alone.
    weights = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        weights.update(name.encode())
        weights.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        weights.update(tensor.detach().cpu().contiguous().numpy().tobytes())

    @torch.inference_mode()
    def features(record, flip):
        with Image.open(record['path']) as image:
            image = image.convert('RGB')
        if flip:
            image = ImageOps.mirror(image)
        # Anisotropic full-frame coverage, explicitly avoiding center crop.
        image = image.resize((224, 224), resample=Image.Resampling.BICUBIC)
        pixels = processor(images=image, do_resize=False, do_center_crop=False,
                           return_tensors='pt')['pixel_values'].to(device)
        tokens = model(pixel_values=pixels).last_hidden_state[:, 1:]
        tokens = model.vision_model.post_layernorm(tokens)
        if tokens.shape != (1, 256, 1024) or not torch.isfinite(tokens).all():
            raise ValueError('Unexpected/nonfinite CLIP patch features')
        return tokens[0].float().cpu().numpy()

    records = sorted((r for r in manifest['records'] if r['split'] == 'train'),
                     key=lambda r: hashlib.sha256(f"pca-v1:{r['source_id']}".encode()).hexdigest())
    fit_records = records[:200]
    if not fit_records:
        raise ValueError('No training sources')
    print(f'Fitting 32D PCA on {len(fit_records)} training sources, original orientation')
    sample = np.concatenate([features(r, False) for r in fit_records])
    pca = PCA(n_components=32, svd_solver='randomized', random_state=20261204)
    pca.fit(sample)
    projected = pca.transform(sample)
    center = projected.mean(0)
    std = projected.std(0, ddof=0)
    if not np.isfinite(projected).all() or np.any(std <= 1e-6):
        raise ValueError('Nonfinite/collapsed projected teacher targets')
    np.savez(output / 'projection.npz', mean=pca.mean_, components=pca.components_,
             center=center, std=np.maximum(std, 1e-6))
    del sample, projected
    files = {'projection.npz': sha256(output / 'projection.npz')}
    for i, record in enumerate(records):
        if sha256(record['path']) != record['image_sha256']:
            raise ValueError('Source changed after manifest audit')
        for flip in (False, True):
            raw = features(record, flip)
            compressed = ((raw-pca.mean_) @ pca.components_.T - center) / np.maximum(std, 1e-6)
            if not np.isfinite(compressed).all():
                raise ValueError('Nonfinite cached features')
            cache = torch.from_numpy(compressed.T.reshape(32, 16, 16).copy()).half()
            name = f"{record['source_id']}_{int(flip)}.pt"
            atomic_torch_save(cache, output / name)
            files[name] = sha256(output / name)
        if i % 50 == 0:
            print(f'Teacher cache: {i+1}/{len(records)} sources', flush=True)
    import sklearn, transformers
    save_json(metadata_path, dict(schema='aufe-spatial-teacher-v1', model=model_name,
        revision=revision, loaded_tensor_sha256=weights.hexdigest(),
        manifest_sha256=sha256(manifest_path), files=files,
        fit_source_ids=[r['source_id'] for r in fit_records],
        preprocessing='RGB; PIL bicubic full-frame 224x224; no center crop; pinned CLIP normalization',
        features='last hidden patch tokens excluding CLS; vision post_layernorm; float32 extraction',
        cache_dtype='float16', pca='randomized, random_state=20261204, 32 dimensions',
        versions=dict(torch=torch.__version__, sklearn=sklearn.__version__, transformers=transformers.__version__)))
    print('Complete teacher cache:', metadata_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    precompute(args.manifest, args.output, args.revision, args.device)
