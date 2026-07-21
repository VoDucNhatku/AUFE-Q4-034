"""train_q4.py — A-to-Z training entry point for AUFE-Q4 (paper 034 / C-005).

Faithful copy of UNIC/main.py + engine.train_one_epoch with ONLY these
deliberate changes (each one fixes a reported baseline error or implements a
plan item; see notes/034-q4-code-report.md):

  FIX-1  DETR-R50 init: fresh runs load the official DETR-R50 checkpoint and
         report the matched-tensor count (upstream defaulted --resume to a
         non-existent path and strict=False swallowed the failure).
  FIX-2  Effective batch 8: micro-batch (--batch_size, default 2 for 1 GPU)
         x --grad_accum (default 4) = paper's batch 8, via gradient
         accumulation. LR schedule unchanged (StepLR drop @30).
  FIX-3  No hardcoded CUDA_VISIBLE_DEVICES / device "4" — device is
         auto-detected, overridable with --device.
  FIX-4  Resume carries RNG states (torch/cuda/numpy/random) on top of the
         upstream keys {model, ema, optimizer, lr_scheduler, epoch, args} —
         same key layout, strictly additive, so upstream checkpoints still
         load and Q4 checkpoints stay readable by upstream code.

  Q4-1   Model/criterion built by UNIC_Q4.build_q4 (AUFE heads + L_ext^AU +
         L_rank). Ablation switches: --enable_aes/--enable_unc/--rank_coef
         map to rows R0..R4 of the plan.
  Q4-2   TeacherDataset wrapper adds target['aes_teacher'] ([aes_dim,g,g]
         float tensor) loaded from --aes_teacher_dir/<image_id>.npy. Upstream
         dataset code untouched.
  Q4-3   Uncertainty ramp-up (risk table of 034-new-plan.md): the s-term is
         scaled by min(1, epoch/--unc_ramp_epochs); AUFE-head params get
         lr = --lr * --aufe_lr_scale (default 0.1).

Run examples (see modal_apps/034-q4/ for the cloud version):
  (--outpainting AND --outside_ratio are both required, as in upstream
   train.sh — without --outside_ratio the dataset omits small_sign_in_all
   and the outpainting transform fails on the first batch)
  R0 fixed baseline : python -m UNIC_Q4.train_q4 --outpainting --outside_ratio \
                        --output_dir out/R0 \
                        --enable_aes 0 --enable_unc 0 --rank_coef 0
  R4 full Q4        : python -m UNIC_Q4.train_q4 --outpainting --outside_ratio \
                        --output_dir out/R4 \
                        --enable_aes 1 --enable_unc 1 --rank_coef 0.1 \
                        --aes_teacher_dir precomputed/aes
"""
import argparse
import datetime
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import path_setup  # noqa: F401  — must precede upstream imports

import util.misc as utils
from datasets import build_dataset
from engine import evaluate
from ema_pytorch import EMA

from .conditional_detr_q4 import build_q4, load_detr_r50_pretrain

if sys.platform != 'win32':
    torch.multiprocessing.set_sharing_strategy('file_system')


# ----------------------------------------------------------------------
# args = upstream get_args_parser (copied verbatim, minus the broken
# --resume default and CUDA hardcode) + Q4 flags.
# ----------------------------------------------------------------------
def get_args_parser():
    parser = argparse.ArgumentParser('AUFE-Q4 trainer', add_help=False)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--lr_backbone', default=1e-5, type=float)
    parser.add_argument('--batch_size', default=2, type=int,
                        help='micro-batch per step; effective batch = batch_size * grad_accum')
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--epochs', default=40, type=int)
    parser.add_argument('--lr_drop', default=30, type=int)
    parser.add_argument('--clip_max_norm', default=0.1, type=float)

    parser.add_argument('--frozen_weights', type=str, default=None)
    parser.add_argument('--backbone', default='resnet50', type=str)
    parser.add_argument('--dilation', action='store_true')
    parser.add_argument('--position_embedding', default='sine', type=str,
                        choices=('sine', 'learned'))
    parser.add_argument('--enc_layers', default=6, type=int)
    parser.add_argument('--dec_layers', default=6, type=int)
    parser.add_argument('--dim_feedforward', default=2048, type=int)
    parser.add_argument('--hidden_dim', default=256, type=int)
    parser.add_argument('--dropout', default=0.1, type=float)
    parser.add_argument('--nheads', default=8, type=int)
    parser.add_argument('--num_queries', default=90, type=int)
    parser.add_argument('--pre_norm', action='store_true')

    parser.add_argument('--no_aux_loss', dest='aux_loss', action='store_false')
    parser.add_argument('--set_cost_class', default=0.4, type=float)
    parser.add_argument('--set_cost_bbox', default=1, type=float)
    parser.add_argument('--set_cost_giou', default=0.4, type=float)
    parser.add_argument('--token_loss_coef', default=1.0, type=float)
    parser.add_argument('--cls_loss_coef', default=0.06, type=float)
    parser.add_argument('--bbox_loss_coef', default=1, type=float)
    parser.add_argument('--giou_loss_coef', default=0.4, type=float)
    parser.add_argument('--focal_alpha', default=0.25, type=float)

    parser.add_argument('--dataset_file', default='coco')
    parser.add_argument('--coco_path', type=str, default='./GAIC2')
    parser.add_argument('--remove_difficult', action='store_true')
    parser.add_argument('--output_dir', default='')
    parser.add_argument('--device', default=None,
                        help='cuda / cpu; default auto-detect (FIX-3)')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--resume', default='', help='checkpoint to resume from (FIX-1: no bogus default)')
    parser.add_argument('--start_epoch', default=0, type=int)
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--num_workers', default=4, type=int)

    parser.add_argument('--outside_ratio', action='store_true')
    parser.add_argument('--label_class', type=str, default='soft')
    parser.add_argument('--outpainting', action='store_true')
    parser.add_argument('--output_num', default=2, type=int)
    parser.add_argument('--print_pic', action='store_true')
    parser.add_argument('--masks', action='store_true')

    # ---- Q4 flags ----
    parser.add_argument('--grad_accum', default=4, type=int,
                        help='FIX-2: optimizer steps every N micro-batches')
    parser.add_argument('--detr_pretrain', default='',
                        help='local path to detr-r50-e632da11.pth; empty = download')
    parser.add_argument('--no_detr_init', action='store_true',
                        help='skip DETR-R50 init (debug only)')
    parser.add_argument('--aes_dim', default=32, type=int)
    parser.add_argument('--enable_aes', default=1, type=int, choices=(0, 1))
    parser.add_argument('--enable_unc', default=1, type=int, choices=(0, 1))
    parser.add_argument('--lambda_a', default=1.0, type=float)
    parser.add_argument('--rank_coef', default=0.0, type=float,
                        help='lambda_r; 0 disables L_rank (R0..R3)')
    parser.add_argument('--rank_delta', default=0.5, type=float)
    parser.add_argument('--rank_tau', default=0.1, type=float)
    parser.add_argument('--aes_teacher_dir', default='',
                        help='dir of per-image <image_id>.npy teacher maps')
    parser.add_argument('--aes_teacher_optional', action='store_true',
                        help='tolerate missing teacher files (pilot subsets)')
    parser.add_argument('--unc_ramp_epochs', default=5, type=int)
    parser.add_argument('--aufe_lr_scale', default=0.1, type=float)
    return parser


# ----------------------------------------------------------------------
# Q4-2: dataset wrapper (upstream dataset untouched)
# ----------------------------------------------------------------------
class TeacherDataset(torch.utils.data.Dataset):
    def __init__(self, base, teacher_dir, optional=False):
        self.base = base
        self.teacher_dir = Path(teacher_dir)
        self.optional = optional
        self._warned = 0

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, img_teacher, target = self.base[idx]
        image_id = int(target['image_id'][0])
        f = self.teacher_dir / f"{image_id}.npy"
        if f.exists():
            arr = np.load(str(f))
            target['aes_teacher'] = torch.from_numpy(arr).float()
        elif not self.optional:
            raise FileNotFoundError(
                f"teacher map missing: {f} — run precompute_teacher.py first "
                "or pass --aes_teacher_optional for subset pilots")
        elif self._warned < 5:
            print(f"[teacher] missing {f.name}, aes residual skipped for this sample")
            self._warned += 1
        return img, img_teacher, target


# ----------------------------------------------------------------------
# train loop = engine.train_one_epoch + FIX-2 accumulation + Q4-3 ramp
# ----------------------------------------------------------------------
def train_one_epoch_q4(model, ema, criterion, data_loader, optimizer, device,
                       epoch, max_norm, label_class, grad_accum, unc_ramp_epochs):
    model.train()
    ema.eval()
    criterion.train()
    if unc_ramp_epochs > 0:
        criterion.unc_weight = min(1.0, epoch / float(unc_ramp_epochs))
    else:
        criterion.unc_weight = 1.0

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10
    if epoch >= 20:
        label_class = 'SD'
    print(f"label_class={label_class}  unc_weight={criterion.unc_weight:.2f}")

    optimizer.zero_grad()
    step_in_accum = 0
    for samples, samples_all, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device)
        samples_all = samples_all.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples, True, label_class)
        with torch.no_grad():
            outputs_all = ema(samples_all, False, label_class)

        loss_dict = criterion(outputs, targets, outputs_all, label_class)
        weight_dict = criterion.weight_dict
        losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v for k, v in loss_dict_reduced.items()}
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        loss_value = sum(loss_dict_reduced_scaled.values()).item()
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        (losses / grad_accum).backward()
        step_in_accum += 1
        if step_in_accum == grad_accum:
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
            optimizer.zero_grad()
            ema.update()          # once per EFFECTIVE batch = upstream cadence
            step_in_accum = 0

        metric_logger.update(loss=loss_value, **loss_dict_reduced_scaled,
                             **loss_dict_reduced_unscaled)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    # flush a trailing partial accumulation window
    if step_in_accum > 0:
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()
        optimizer.zero_grad()
        ema.update()

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


# ----------------------------------------------------------------------
# FIX-4 checkpoint helpers (upstream keys + RNG, strictly additive)
# ----------------------------------------------------------------------
def rng_state_dict():
    state = {'torch': torch.get_rng_state(),
             'numpy': np.random.get_state(),
             'python': random.getstate()}
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def load_rng_state(state):
    torch.set_rng_state(state['torch'].cpu() if hasattr(state['torch'], 'cpu') else state['torch'])
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])
    if 'cuda' in state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])
        except RuntimeError as e:
            print(f"[resume] cuda RNG not restored ({e}) — different GPU count; continuing")


def main(args):
    if args.device is None:
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(args.device)
    print(f"device={device}  micro-batch={args.batch_size} x accum={args.grad_accum} "
          f"= effective {args.batch_size * args.grad_accum}")
    print(args)

    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model, criterion, postprocessors = build_q4(args)
    model.to(device)
    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params:', n_parameters)

    # Q4-3: AUFE heads at lower LR; otherwise upstream param split.
    param_dicts = [
        {"params": [p for n, p in model_without_ddp.named_parameters()
                    if "backbone" not in n and "aufe" not in n and p.requires_grad]},
        {"params": [p for n, p in model_without_ddp.named_parameters()
                    if "backbone" in n and p.requires_grad],
         "lr": args.lr_backbone},
        {"params": [p for n, p in model_without_ddp.named_parameters()
                    if "aufe" in n and p.requires_grad],
         "lr": args.lr * args.aufe_lr_scale},
    ]
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop)

    dataset_train = build_dataset(image_set='train', args=args)
    dataset_val = build_dataset(image_set='val', args=args)
    if args.aes_teacher_dir and args.enable_aes:
        dataset_train = TeacherDataset(dataset_train, args.aes_teacher_dir,
                                       optional=args.aes_teacher_optional)

    sampler_train = torch.utils.data.RandomSampler(dataset_train)
    sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    batch_sampler_train = torch.utils.data.BatchSampler(
        sampler_train, args.batch_size, drop_last=True)
    data_loader_train = DataLoader(dataset_train, batch_sampler=batch_sampler_train,
                                   collate_fn=utils.collate_fn, num_workers=args.num_workers)
    data_loader_val = DataLoader(dataset_val, args.batch_size, sampler=sampler_val,
                                 drop_last=False, collate_fn=utils.collate_fn,
                                 num_workers=args.num_workers)

    output_dir = Path(args.output_dir) if args.output_dir else None

    ema = EMA(model_without_ddp, beta=0.995, update_every=10)
    ema.to(device)

    if args.resume:
        # weights_only=False: our own checkpoint carries RNG states (numpy) + args dict
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        missing, unexpected = model_without_ddp.load_state_dict(checkpoint['model'], strict=False)
        print(f"[resume] model loaded, missing={len(missing)} unexpected={len(unexpected)}")
        if 'ema' in checkpoint:
            ema.load_state_dict(checkpoint['ema'], strict=False)
        if not args.eval and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint \
                and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            args.start_epoch = checkpoint['epoch'] + 1
        if 'rng' in checkpoint and not args.eval:
            load_rng_state(checkpoint['rng'])
        print(f"[resume] continuing from epoch {args.start_epoch}")
    elif not args.no_detr_init and not args.eval:
        # FIX-1: fresh run -> verified DETR-R50 init with a loud matched count.
        load_detr_r50_pretrain(model_without_ddp,
                               args.detr_pretrain if args.detr_pretrain else None)
        # re-sync EMA to the initialised weights
        ema = EMA(model_without_ddp, beta=0.995, update_every=10)
        ema.to(device)

    if args.eval:
        evaluate(model, ema, criterion, postprocessors, data_loader_val, device,
                 args.output_dir, args.output_num, args.print_pic, args.coco_path,
                 args.outpainting, args.outside_ratio)
        return

    print("Start training")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        train_stats = train_one_epoch_q4(
            model, ema, criterion, data_loader_train, optimizer, device, epoch,
            args.clip_max_norm, args.label_class, args.grad_accum, args.unc_ramp_epochs)
        lr_scheduler.step()

        if output_dir:
            ckpt = {
                'model': model_without_ddp.state_dict(),
                'ema': ema.state_dict(),
                'optimizer': optimizer.state_dict(),
                'lr_scheduler': lr_scheduler.state_dict(),
                'epoch': epoch,
                'args': vars(args),           # dict, not Namespace: portable unpickle
                'rng': rng_state_dict(),      # FIX-4
            }
            # atomic write: never leave a torn checkpoint.pth on credit cut-off
            tmp = output_dir / 'checkpoint.tmp'
            utils.save_on_master(ckpt, tmp)
            tmp.replace(output_dir / 'checkpoint.pth')
            utils.save_on_master(ckpt, output_dir / f'checkpoint{epoch:04}.pth')
            # sha256 sidecar: verifies integrity after a download -> switch
            # account -> re-upload round trip (yeu cau "khong sai lech cau truc")
            digest = hashlib.sha256((output_dir / 'checkpoint.pth').read_bytes()).hexdigest()
            (output_dir / 'checkpoint.sha256').write_text(digest + '\n')

        test_stats = evaluate(model, ema, criterion, postprocessors, data_loader_val,
                              device, args.output_dir, args.output_num, args.print_pic,
                              args.coco_path, args.outpainting, args.outside_ratio)

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                     **{f'test_{k}': v for k, v in test_stats.items()},
                     'epoch': epoch, 'n_parameters': n_parameters}
        if output_dir:
            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    print('Training time {}'.format(str(datetime.timedelta(seconds=int(total_time)))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser('AUFE-Q4 training/eval', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
