"""Epoch-resumable development pilot. Does not implement/release the final grid."""
import argparse
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from ema_pytorch import EMA
from . import path_setup  # noqa: F401
from util.misc import collate_fn
from .spatial_data import SpatialDataset, save_json, sha256
from .spatial_model import build_spatial, model_args, load_detr_r50_pretrain
from .spatial_targets import spatial_loss
from .evaluate_spatial import score_record, aggregate
from .precompute_spatial_teacher import atomic_torch_save


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def initialize(path, seed, detr_path):
    path = Path(path)
    if path.exists():
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        if ckpt['seed'] != seed or ckpt['detr_sha256'] != sha256(detr_path):
            raise ValueError('Common initialization has a different seed/pretrained checkpoint')
        return
    seed_all(seed)
    model, _ = build_spatial('A')
    load_detr_r50_pretrain(model, detr_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(dict(model=model.state_dict(), seed=seed, detr_sha256=sha256(detr_path)), path)
    print('Saved common initialization', sha256(path))


def train_epoch(model, ema, criterion, loader, optimizer, device, epoch, arm, seed, accum):
    model.train()
    criterion.train()
    ema.eval()
    loader.dataset.epoch = epoch
    label = 'SD' if epoch >= 20 else 'soft'
    optimizer.zero_grad(set_to_none=True)
    loss_sum, examples, coverage = 0., 0, np.zeros(4, dtype=np.int64)
    start = time.monotonic()
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    # Fixed batch sizes except the last. Normalize each accumulation window by
    # its ACTUAL example count, including its trailing partial window.
    for step, (samples, full, targets) in enumerate(loader):
        samples, full = samples.to(device), full.to(device)
        targets = [{key: value.to(device) for key, value in t.items()} for t in targets]
        output = model(samples, True, label)
        with torch.no_grad():
            ema_output = ema(full, False, label)
        losses = criterion(output, targets, ema_output, label)
        loss = sum(value * criterion.weight_dict[key] for key, value in losses.items()
                   if key in criterion.weight_dict)
        if arm != 'U':
            aux, counts = spatial_loss(output['aes_map'], targets, arm, seed, epoch)
            loss = loss + aux  # fixed weight 1; A contributes exactly zero
            for nv, no, k in counts:
                coverage += [nv, no, k, int(k == 0)]
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite loss at epoch {epoch}, step {step}')
        window_start = (step // accum) * accum
        window_end = min(window_start + accum, len(loader))
        remaining = len(loader.dataset) - window_start * loader.batch_size
        window_examples = min((window_end-window_start)*loader.batch_size, remaining)
        batch_examples = len(targets)
        (loss * batch_examples / window_examples).backward()
        if step+1 == window_end:
            torch.nn.utils.clip_grad_norm_(model.parameters(), .1, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            ema.update()
        loss_sum += float(loss.detach()) * batch_examples
        examples += batch_examples
        if step % 20 == 0 or step+1 == len(loader):
            print(f'{arm} epoch={epoch} batch={step+1}/{len(loader)} loss={float(loss.detach()):.5f}', flush=True)
    elapsed = time.monotonic() - start
    return dict(loss=loss_sum/examples, examples=examples, seconds=elapsed,
                peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30 if device == 'cuda' else None,
                visible_eligible=int(coverage[0]), outside_eligible=int(coverage[1]),
                selected_per_region=int(coverage[2]), zero_support_samples=int(coverage[3]))


@torch.inference_mode()
def evaluate(model, loader, device, provenance):
    model.eval()
    records = []
    for samples, unused_full, targets in loader:
        # Neither full images nor CLIP/cache are forwarded to the student.
        output = model(samples.to(device), True, 'soft')
        for i, target in enumerate(targets):
            prediction = {key: output[key][i].cpu() for key in ('pred_logits','pred_boxes')}
            records.append({**score_record(prediction, target), **provenance})
    expected = [(r['source_id'], vi) for r in loader.dataset.records for vi in range(len(r['views']))]
    return records, aggregate(records, expected)


@torch.inference_mode()
def benchmark_dev_throughput(model, loader, device, max_views):
    if max_views <= 0:
        return None
    model.eval()
    seen = 0
    start = time.monotonic()
    for samples, unused_full, targets in loader:
        output = model(samples.to(device), True, 'soft')
        for i, target in enumerate(targets):
            prediction = {key: output[key][i].cpu() for key in ('pred_logits', 'pred_boxes')}
            score_record(prediction, target)
            seen += 1
            if seen >= max_views:
                break
        if seen >= max_views:
            break
    elapsed = time.monotonic() - start
    return dict(views=seen, seconds=elapsed, seconds_per_view=elapsed / max(1, seen))


def run(args):
    if args.seed != 101 or not 1 <= args.epochs <= 5:
        raise ValueError('This release is the seed101, <=5 epoch DEVELOPMENT pilot only')
    if args.batch_size < 1 or args.grad_accum < 1:
        raise ValueError('Invalid effective batch')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Select a Colab GPU runtime before starting training')
    initialize(args.init, args.seed, args.detr_pretrain)
    manifest = json.loads(Path(args.manifest).read_text())
    teacher = Path(args.teacher)
    teacher_meta = json.loads((teacher / 'teacher.json').read_text())
    if teacher_meta['manifest_sha256'] != sha256(args.manifest):
        raise ValueError('Teacher/data manifest mismatch')
    for name, expected_hash in teacher_meta['files'].items():
        if sha256(teacher / name) != expected_hash:
            raise ValueError(f'Corrupt/incomplete teacher artifact: {name}')
    for r in manifest['records']:
        if sha256(r['path']) != r['image_sha256']:
            raise ValueError('Data changed after audit')
    code_root = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(['git','rev-parse','HEAD'], cwd=code_root, text=True).strip()
    dirty = subprocess.check_output(['git','status','--porcelain','--untracked-files=no'], cwd=code_root, text=True).strip()
    if dirty:
        raise RuntimeError('Training requires a clean tracked source checkout')
    source_paths = sorted((code_root/'UNIC_Q4').rglob('*.py'))
    relative_paths = [p.relative_to(code_root).as_posix() for p in source_paths]
    subprocess.run(['git','ls-files','--error-unmatch',*relative_paths], cwd=code_root,
                   stdout=subprocess.DEVNULL, check=True)
    submodule = subprocess.check_output(['git','submodule','status','--recursive'],cwd=code_root,text=True)
    if any(line and line[0] != ' ' for line in submodule.splitlines()):
        raise RuntimeError('Submodule differs from the committed revision')
    if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=path_setup.UNIC_ROOT,text=True).strip():
        raise RuntimeError('Upstream source has local changes')
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    contract = dict(protocol='development-pilot-v1', code_commit=commit, arm=args.arm,
        source_sha256={name:sha256(code_root/name) for name in relative_paths},
        seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, grad_accum=args.grad_accum,
        manifest_sha256=sha256(args.manifest), teacher_metadata_sha256=sha256(teacher/'teacher.json'),
        initialization_sha256=sha256(args.init), lr=1e-4, lr_backbone=1e-5, weight_decay=1e-4,
        lr_drop=30, aux_weight=1., precision='float32', device=args.device,
        torch_version=torch.__version__, cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if args.device == 'cuda' else 'CPU',
        ema='ema-pytorch beta=.995 update_every=10, package defaults otherwise')
    config_path = output_dir / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != contract:
        raise ValueError('Run directory contains a different immutable pilot configuration')
    save_json(config_path, contract)
    seed_all(args.seed)
    model, criterion = build_spatial(args.arm, model_args(args.device))
    initial = torch.load(args.init, map_location='cpu', weights_only=False)['model']
    if args.arm == 'U':
        initial = {k: v for k, v in initial.items() if not k.startswith('transformer.spatial.')}
    model.load_state_dict(initial, strict=True)
    model.to(args.device)
    criterion.to(args.device)
    groups = [dict(params=[p for n,p in model.named_parameters() if p.requires_grad and 'backbone' not in n]),
              dict(params=[p for n,p in model.named_parameters() if p.requires_grad and 'backbone' in n], lr=1e-5)]
    optimizer = torch.optim.AdamW(groups, lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 30)
    ema = EMA(model, beta=.995, update_every=10).to(args.device)
    train_set = SpatialDataset(manifest, 'train', args.seed, teacher if args.arm != 'U' else None)
    dev_set = SpatialDataset(manifest, 'dev', args.seed)
    sampler_rng = torch.Generator()
    sampler_rng.manual_seed(args.seed)
    loader_rng = torch.Generator().manual_seed(args.seed+1)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, drop_last=False,
        sampler=RandomSampler(train_set, generator=sampler_rng), num_workers=0,
        generator=loader_rng, collate_fn=collate_fn)
    dev_workers = 2 if args.device == 'cuda' else 0
    dev_loader = DataLoader(dev_set, batch_size=1, num_workers=dev_workers, collate_fn=collate_fn,
                            generator=torch.Generator().manual_seed(0))
    checkpoint_path = output_dir / 'checkpoint.pth'
    start = 0
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
        if checkpoint['contract'] != contract:
            raise ValueError('Checkpoint/configuration mismatch')
        model.load_state_dict(checkpoint['model'], strict=True)
        ema.load_state_dict(checkpoint['ema'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        restore_rng(checkpoint['rng'])
        sampler_rng.set_state(checkpoint['sampler_rng'].cpu())
        loader_rng.set_state(checkpoint['loader_rng'].cpu())
        start = checkpoint['epoch'] + 1
        # If interrupted during evaluation, finish that epoch's evidence first.
        if not (output_dir / f'epoch-{start-1:02d}.json').exists():
            finish_epoch(model, dev_loader, args, output_dir, checkpoint_path,
                         start-1, checkpoint['train_stats'], sha256(config_path))
        print('Resuming at epoch', start)
    end = min(args.epochs, args.stop_after_epoch or args.epochs)
    for epoch in range(start, end):
        epoch_started = time.monotonic()
        stats = train_epoch(model, ema, criterion, train_loader, optimizer, args.device,
                            epoch, args.arm, args.seed, args.grad_accum)
        scheduler.step()
        checkpoint = dict(contract=contract, model=model.state_dict(), ema=ema.state_dict(),
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), epoch=epoch,
            rng=rng_state(), sampler_rng=sampler_rng.get_state(), loader_rng=loader_rng.get_state(),
            train_stats=stats)
        atomic_torch_save(checkpoint, checkpoint_path)
        finish_epoch(model, dev_loader, args, output_dir, checkpoint_path, epoch, stats, sha256(config_path), epoch_started)
    if end == args.epochs:
        print('Pilot finished. Final metrics:', output_dir / f'epoch-{args.epochs-1:02d}.json')
    else:
        print(f'Calibration stopped at {end}/{args.epochs} epochs. Rerun without --stop-after-epoch to resume.')


def finish_epoch(model, loader, args, output, checkpoint, epoch, stats, config_hash, epoch_started=None):
    ckpt_hash = sha256(checkpoint)
    is_final_epoch = (epoch == args.epochs - 1)
    metrics = None
    dev_benchmark = None
    if is_final_epoch:
        records, metrics = evaluate(model, loader, args.device, dict(arm=args.arm, seed=args.seed,
            epoch=epoch, checkpoint_sha256=ckpt_hash, config_sha256=config_hash))
        save_json(output / f'predictions-{epoch:02d}.json', records)
    elif args.benchmark_dev_views > 0 and epoch == 0:
        dev_benchmark = benchmark_dev_throughput(model, loader, args.device, args.benchmark_dev_views)
    payload = dict(train=stats, dev=metrics,
        checkpoint_sha256=ckpt_hash, config_sha256=config_hash, epoch=epoch,
        observed_epoch_seconds=time.monotonic()-epoch_started if epoch_started is not None else None)
    if dev_benchmark is not None:
        payload['dev_benchmark'] = dev_benchmark
    save_json(output / f'epoch-{epoch:02d}.json', payload)
    (output / 'checkpoint.sha256').write_text(ckpt_hash+'\n')
    print(json.dumps(dict(arm=args.arm, epoch=epoch, train=stats, dev=metrics, dev_benchmark=dev_benchmark)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','teacher','init','detr-pretrain','output'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--arm', choices=('U','A','V','O'), required=True)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--grad-accum', type=int, default=8)
    parser.add_argument('--device', default='cuda', choices=('cpu','cuda'))
    parser.add_argument('--stop-after-epoch', type=int, default=0,
                        help='Stop at this completed epoch count without changing the 5-epoch contract')
    parser.add_argument('--benchmark-dev-views', type=int, default=0,
                        help='Optional timed dev-view sample on epoch 0 for calibration cost estimation')
    run(parser.parse_args())
