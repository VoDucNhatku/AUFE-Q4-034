"""Audited source-disjoint development manifest and deterministic UNIC transforms."""
import argparse
import ast
import hashlib
import importlib.util
import json
import random
from pathlib import Path

import torch
from PIL import Image
from . import path_setup
from .spatial_targets import sample_targets
from util.box_ops import box_iou

# Load this one upstream file without datasets/__init__ importing unrelated models.
_spec = importlib.util.spec_from_file_location('unic_pilot_transforms',
                                             path_setup.UNIC_ROOT / 'datasets/transforms.py')
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding='utf-8')
    temporary.replace(path)


def prepare(train_json, test_json, image_root, output, dev_fraction=.1, split_seed=20261204):
    """Use released training-view membership, then hold out sources for development."""
    if not 0 < dev_fraction < .5:
        raise ValueError('Invalid development fraction')
    train = json.loads(Path(train_json).read_text())
    test = json.loads(Path(test_json).read_text())
    images = {int(x['id']): x for x in train['images']}
    test_ids = {int(x['id']) for x in test['images']}
    if set(images) & test_ids:
        raise ValueError('Train/test source IDs overlap; resolve dataset identity before running')
    if len(images) != len(train['images']):
        raise ValueError('Duplicate training image IDs')
    annotations = {key: [] for key in images}
    for ann in train['annotations']:
        annotations[int(ann['image_id'])].append(ann)
    paths = {}
    for path in Path(image_root).rglob('*'):
        if path.suffix.lower() in ('.jpg', '.jpeg', '.png'):
            paths.setdefault(path.name, []).append(path.resolve())
    # The released index list selects indices in sorted COCO IDs.
    selected = [int(x) for x in (path_setup.UNIC_ROOT / 'init_view/idx_train.txt').read_text().split()]
    if len(selected) != len(set(selected)):
        raise ValueError('Repeated released training indices')
    sorted_ids = sorted(images)
    view_paths = {}
    for path in (path_setup.UNIC_ROOT / 'init_view/init_crop').glob('train_*.txt'):
        _, sid, index = path.stem.split('_')
        view_paths[int(index)] = (int(sid), path)
    records, empty = [], []
    pixels = {}
    for index in selected:
        sid = sorted_ids[index]
        encoded_id, view_path = view_paths[index]
        if sid != encoded_id:
            raise ValueError(f'View/COCO source mismatch: index {index}')
        views = [ast.literal_eval(line) for line in view_path.read_text().splitlines() if line.strip()]
        if not views:
            empty.append(sid)
            continue
        info = images[sid]
        candidates = paths.get(Path(info['file_name']).name, [])
        if len(candidates) != 1:
            raise ValueError(f'Expected exactly one image for source {sid}, found {len(candidates)}')
        path = candidates[0]
        with Image.open(path) as image:
            image = image.convert('RGB')
            w, h = image.size
            if [w, h] != [int(info['width']), int(info['height'])]:
                raise ValueError(f'Annotation/image size mismatch: {sid}')
            pixel_hash = hashlib.sha256(f'{w},{h}:'.encode() + image.tobytes()).hexdigest()
        if pixel_hash in pixels:
            raise ValueError(f'Exact duplicate sources: {sid}, {pixels[pixel_hash]}')
        pixels[pixel_hash] = sid
        clean_views = []
        for v in views:
            v = [int(x) for x in v]  # match released integer crop coordinates
            if len(v) != 4 or not (0 <= v[0] < v[2] <= w and 0 <= v[1] < v[3] <= h):
                raise ValueError(f'Invalid initial view for source {sid}')
            clean_views.append(v)
        anns = sorted(annotations[sid], key=lambda x: x['id'])
        if len(anns) < 10 or len({a['id'] for a in anns}) != len(anns):
            raise ValueError(f'Insufficient/duplicate crop annotations: {sid}')
        for a in anns:
            if a.get('iscrowd', 0) or int(a['category_id']) != 0:
                raise ValueError('Pilot requires the released single-class, category_id=0 annotations')
            if a['gt_flag'] not in (0, 1) or not torch.isfinite(torch.tensor(a['score'])):
                raise ValueError(f'Invalid score/gt_flag: {sid}')
            x, y, bw, bh = a['bbox']
            if not all(torch.isfinite(torch.tensor(a['bbox']))) or min(bw, bh) <= 0:
                raise ValueError(f'Invalid crop box: {sid}')
            if not (0 <= x < x+bw <= w and 0 <= y < y+bh <= h):
                raise ValueError(f'Out-of-image crop annotation: {sid}')
        records.append(dict(source_id=sid, path=str(path), width=w, height=h,
                            image_sha256=sha256(path), pixel_sha256=pixel_hash,
                            views=clean_views, annotations=anns))
    if len(records) < 10:
        raise ValueError('Too few sources for the development pilot')
    order = sorted(x['source_id'] for x in records)
    random.Random(split_seed).shuffle(order)
    dev_ids = set(order[:max(1, round(len(order)*dev_fraction))])
    for record in records:
        record['split'] = 'dev' if record['source_id'] in dev_ids else 'train'
    manifest = dict(schema='aufe-spatial-pilot-v1', split_seed=split_seed,
        dev_fraction=dev_fraction, records=records, excluded_empty_train_views=empty,
        train_annotation_sha256=sha256(train_json), test_annotation_sha256=sha256(test_json),
        released_index_sha256=sha256(path_setup.UNIC_ROOT / 'init_view/idx_train.txt'),
        test_source_ids=sorted(test_ids), test_access='identity metadata only; no test evaluation',
        duplicate_audit='Exact RGB pixel duplicates rejected among eligible training sources. '
                        'Near-duplicates and train/test pixel duplicates remain unaudited; pilot only.')
    save_json(output, manifest)
    print(json.dumps(dict(sources=len(records), train=len(records)-len(dev_ids),
                         dev=len(dev_ids), excluded_empty=len(empty), manifest_sha256=sha256(output))))
    return manifest


class SpatialDataset(torch.utils.data.Dataset):
    def __init__(self, manifest, split, seed=101, teacher_dir=None):
        self.records = [x for x in manifest['records'] if x['split'] == split]
        self.split, self.seed, self.epoch = split, seed, 0
        self.teacher_dir = Path(teacher_dir) if teacher_dir else None
        self._dev_source_cache = None
        self.entries = [(i, j) for i, r in enumerate(self.records)
                        for j in (range(len(r['views'])) if split == 'dev' else [None])]

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        ri, vi = self.entries[index]
        record = self.records[ri]
        sid = record['source_id']
        rng = random.Random(self.seed * 1000000007 + self.epoch * 1000003 + sid)
        vi = rng.randrange(len(record['views'])) if vi is None else vi
        view = record['views'][vi]
        flipped = self.split == 'train' and rng.random() < .5
        scale = rng.choice([384, 480, 576, 672, 768, 864]) if self.split == 'train' else 864
        if self.split == 'dev':
            if self._dev_source_cache is None or self._dev_source_cache[0] != ri:
                with Image.open(record['path']) as image:
                    self._dev_source_cache = (ri, image.convert('RGB'))
            rgb = self._dev_source_cache[1]
            full_w, full_h = rgb.size
            crop = rgb.crop(view)
            # shortcut: 32x32 placeholder avoids full-image resize/normalize on 32k dev views; evaluate ignores full.
            full = Image.new('RGB', (32, 32))
        else:
            with Image.open(record['path']) as image:
                full = image.convert('RGB')
            full_w, full_h = full.size
            crop = full.crop(view)
        boxes = torch.tensor([a['bbox'] for a in record['annotations']], dtype=torch.float32)
        boxes[:, 2:] += boxes[:, :2]
        flags = torch.tensor([a['gt_flag'] for a in record['annotations']])
        flags[box_iou(torch.tensor([view], dtype=torch.float32), boxes)[0][0] < .70] = 0
        x1, y1, x2, y2 = view
        boxes -= torch.tensor([x1, y1, x1, y1])
        target = dict(boxes=boxes, gt_flags=flags,
            labels=torch.zeros(len(boxes), dtype=torch.long),
            scores=torch.tensor([a['score'] for a in record['annotations']], dtype=torch.float32),
            annotation_ids=torch.tensor([a['id'] for a in record['annotations']]),
            image_id=torch.tensor([sid]), view_id=torch.tensor(vi),
            sample_key=torch.tensor(sid * 10000 + vi),
            small_sign=torch.tensor(view, dtype=torch.float32),
            small_sign_in_all=torch.tensor(view)/torch.tensor([full_w, full_h]*2),
            orig_size=torch.tensor([y2-y1, x2-x1]), size=torch.tensor([y2-y1, x2-x1]))
        oriented_view = list(view)
        if flipped:
            crop, full, target = T.hflip(crop, full, target)
            oriented_view = [full.width-x2, y1, full.width-x1, y2]
        # Upstream's scalar resize skips rounding when the short side already
        # equals scale. Force the same intended stride-32 grid in that case too.
        cw, ch = crop.size
        ow, oh = (scale, round(scale*ch/cw/32)*32) if cw < ch else (round(scale*cw/ch/32)*32, scale)
        if min(ow, oh) < 32 or max(ow, oh) > 13330:
            raise ValueError('Unsupported extreme initial-view aspect ratio')
        crop, full, target = T.resize(crop, full, target, (ow, oh))
        crop, full, target = T.ToTensor()(crop, full, target)
        crop, full, target = T.Normalize([.485,.456,.406], [.229,.224,.225])(crop, full, target)
        if crop.shape[-1] % 32 or crop.shape[-2] % 32:
            raise ValueError('Student dimensions must be multiples of 32')
        if self.teacher_dir is not None:
            path = self.teacher_dir / f'{sid}_{int(flipped)}.pt'
            feature = torch.load(path, map_location='cpu', weights_only=True)
            sampled, visible, outside = sample_targets(feature, oriented_view,
                [record['height'], record['width']], [crop.shape[-2]//32, crop.shape[-1]//32])
            target.update(clip_target=sampled, valid_visible=visible, valid_outside=outside)
        return crop, full, target


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('train-json', 'test-json', 'image-root', 'output'):
        parser.add_argument('--'+flag, required=True)
    args = parser.parse_args()
    prepare(args.train_json, args.test_json, args.image_root, args.output)
