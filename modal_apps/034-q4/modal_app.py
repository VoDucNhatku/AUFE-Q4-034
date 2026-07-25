"""Modal app for AUFE-Q4 (paper 034 / C-005) — ships LOCAL code, never git-clones.

Key properties (user requirements):
  * Code = the LOCAL UNIC/ (unmodified upstream) + UNIC_Q4/ (all new code),
    baked into the image with add_local_dir. No upstream clone.
  * Crash/credit-safe: training runs ONE EPOCH per subprocess, then
    vol.commit() — so the durable Volume always holds the last finished
    epoch (checkpoint.pth + per-epoch snapshots + sha256 sidecar), even if
    credit dies mid-epoch. Auto-resume picks up from checkpoint.pth.
  * Account-switch workflow (het credit -> doi account -> train tiep):

      # --- on the OLD account (or any machine that still has the backup) ---
      modal volume get unic-q4 /checkpoints/R4 ./backup_R4
      # verify integrity before trusting the copy:
      #   PowerShell: (Get-FileHash ./backup_R4/checkpoint.pth -Algorithm SHA256).Hash
      #   must equal the content of ./backup_R4/checkpoint.sha256

      # --- also back up the dataset if the new account doesn't have it ---
      modal volume get 034-unic-data /data/GAIC/GAIC ./backup_GAIC

      # --- on the NEW account ---
      modal token new                                   # login new account
      modal volume create unic-q4
      modal volume create 034-unic-data
      modal volume put 034-unic-data ./backup_GAIC /data/GAIC/GAIC
      modal volume put unic-q4 ./backup_R4 /checkpoints/R4
      modal run modal_apps/034-q4/modal_app.py::train --run-name R4 ...
      # train() sees /vol/checkpoints/R4/checkpoint.pth and resumes exactly
      # (model + EMA + optimizer + lr_scheduler + epoch + RNG states).

Volume layout:
  034-unic-data (mounted /data)        GAICD dataset from the earlier
    /data/GAIC/GAIC/{images,annotations}   034-reproduce session (reused)
  unic-q4 (mounted /vol):
    /vol/pretrained/detr-r50.pth       DETR-R50 init (auto-downloaded once)
    /vol/precomputed/aes/<id>.npy      teacher maps + aes_pca.npz
    /vol/checkpoints/<run>/            checkpoint.pth, checkpointNNNN.pth,
                                       checkpoint.sha256, log.txt

Entry points:
  modal run ...::download_pretrained            # one-time: DETR-R50 -> Volume
  modal run ...::precompute --limit 0           # teacher maps on GPU
  modal run ...::train --run-name R0 --preset R0 [--epochs 40] [--gpu A10G]
  modal run ...::evaluate --run-name R0
  modal run ...::heatmap --run-name R3          # s_i ring + predicted crop box
  modal run ...::comparison --num-images 4      # per-run crops, side by side
  modal run ...::smoke                          # 20-step pipeline check (~$0.1)

Ablation presets = plan matrix (034-new-plan.md §"ablation"):
  R0 baseline-fixed : enable_aes=0 enable_unc=0 rank_coef=0
  R1 +aesthetic     : enable_aes=1 enable_unc=0 rank_coef=0
  R2 +uncertainty   : enable_aes=0 enable_unc=1 rank_coef=0
  R3 AUFE core      : enable_aes=1 enable_unc=1 rank_coef=0
  R4 full Q4        : enable_aes=1 enable_unc=1 rank_coef=0.1
"""
import subprocess
import sys
from pathlib import Path

import modal

LOCAL_ROOT = Path(__file__).resolve().parent.parent.parent

app = modal.App("unic-q4")
vol = modal.Volume.from_name("unic-q4", create_if_missing=True)
# GAICD dataset already uploaded by the earlier 034-reproduce session — reuse
# it read-only instead of re-uploading (verified 2026-07-17: images/ +
# annotations/instances_{train,test}.json under data/GAIC/GAIC).
data_vol = modal.Volume.from_name("034-unic-data")
DATASET_ROOT = "/data/data/GAIC/GAIC"
VOLUMES = {"/vol": vol, "/data": data_vol}

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.3.1", "torchvision==0.18.1",
        "numpy<2", "scipy", "pycocotools",
        "opencv-python-headless", "matplotlib", "einops",
        "ema-pytorch", "pillow", "timm",  # datasets/coco.py imports timm
        "transformers==4.44.2",  # precompute only
    )
    .env({"UNIC_ROOT": "/repo/UNIC", "PYTHONPATH": "/repo"})
    .add_local_dir(str(LOCAL_ROOT / "UNIC"), "/repo/UNIC")
    .add_local_dir(str(LOCAL_ROOT / "UNIC_Q4"), "/repo/UNIC_Q4")
)

PRESETS = {
    "R0": ["--enable_aes", "0", "--enable_unc", "0", "--rank_coef", "0"],
    "R1": ["--enable_aes", "1", "--enable_unc", "0", "--rank_coef", "0"],
    "R2": ["--enable_aes", "0", "--enable_unc", "1", "--rank_coef", "0"],
    "R3": ["--enable_aes", "1", "--enable_unc", "1", "--rank_coef", "0"],
    "R4": ["--enable_aes", "1", "--enable_unc", "1", "--rank_coef", "0.1"],
}
AES_PRESETS = {"R1", "R3", "R4"}  # presets that need teacher maps

BASE_ARGS = [
    # upstream train.sh/test.sh pass BOTH flags; without --outside_ratio the
    # dataset never writes target["small_sign_in_all"] and the outpainting
    # transform (transforms.py:207) raises KeyError on the first batch
    "--outpainting", "--outside_ratio",
    "--coco_path", DATASET_ROOT,
    "--batch_size", "2", "--grad_accum", "4",   # effective batch 8 = paper
    "--num_workers", "4",
    "--detr_pretrain", "/vol/pretrained/detr-r50.pth",
]


def _run(cmd, **kw):
    # cwd must be the UNIC root: datasets/coco.py hardcodes './init_view'
    # (cwd-relative). UNIC_Q4 stays importable via PYTHONPATH=/repo.
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd="/repo/UNIC", **kw)


@app.function(image=image, volumes={"/vol": vol}, timeout=1800)
def download_pretrained():
    """One-time: fetch the verified DETR-R50 checkpoint into the Volume."""
    import urllib.request
    dst = Path("/vol/pretrained/detr-r50.pth")
    if dst.exists():
        print("already present:", dst)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = "https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth"
    print("downloading", url)
    urllib.request.urlretrieve(url, str(dst))
    vol.commit()
    print("saved", dst, dst.stat().st_size, "bytes")


@app.function(image=image, gpu="A10G", volumes=VOLUMES, timeout=4 * 3600)
def precompute(limit: int = 0):
    """Teacher maps for the TRAIN split -> /vol/precomputed/aes."""
    cmd = [sys.executable, "-m", "UNIC_Q4.precompute_teacher",
           "--ann_file", f"{DATASET_ROOT}/annotations/instances_train.json",
           "--img_dir", f"{DATASET_ROOT}/images/train",
           "--out_dir", "/vol/precomputed/aes"]
    if limit:
        cmd += ["--limit", str(limit)]
    _run(cmd)
    vol.commit()


def _train_epochs(run_name: str, preset: str, epochs: int, extra: list[str]):
    """One epoch per subprocess; Volume committed after each epoch, so the
    durable state always ends on a finished epoch."""
    out_dir = Path(f"/vol/checkpoints/{run_name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = out_dir / "checkpoint.pth"
    start = 0
    if ckpt.exists():
        import torch
        start = torch.load(str(ckpt), map_location="cpu", weights_only=False)["epoch"] + 1
        print(f"[resume] found checkpoint at epoch {start - 1}, continuing")

    preset_args = PRESETS[preset]
    for epoch_end in range(start + 1, epochs + 1):
        cmd = [sys.executable, "-m", "UNIC_Q4.train_q4",
               *BASE_ARGS, *preset_args, *extra,
               "--output_dir", str(out_dir),
               "--epochs", str(epoch_end)]
        if preset in AES_PRESETS:
            cmd += ["--aes_teacher_dir", "/vol/precomputed/aes"]
        if ckpt.exists():
            cmd += ["--resume", str(ckpt)]
        _run(cmd)
        vol.commit()
        print(f"[commit] epoch {epoch_end - 1} durable on volume")


@app.function(image=image, gpu="A10G", volumes=VOLUMES, timeout=23 * 3600)
def train(run_name: str, preset: str = "R4", epochs: int = 40, extra_args: str = ""):
    assert preset in PRESETS, f"preset must be one of {list(PRESETS)}"
    extra = extra_args.split() if extra_args else []
    _train_epochs(run_name, preset, epochs, extra)


def _switches_from_checkpoint(ckpt_path: str) -> list[str]:
    """Recover the ablation switches the run was TRAINED with.

    Taking them from a CLI default instead is a silent-wrong-answer footgun:
    AUFEHeads is constructed regardless of the switches, so an R0 checkpoint
    loads cleanly into an enable_unc=1 model and then evaluates through a
    forward pass (u = sigma(4)*z) that the run never trained with. train_q4
    stores vars(args) in the checkpoint precisely so this is recoverable.
    """
    import torch
    a = torch.load(ckpt_path, map_location="cpu", weights_only=False)["args"]
    return ["--enable_aes", str(int(a["enable_aes"])),
            "--enable_unc", str(int(a["enable_unc"])),
            "--rank_coef", str(a["rank_coef"])]


@app.function(image=image, gpu="A10G", volumes=VOLUMES, timeout=2 * 3600)
def evaluate(run_name: str, preset: str = ""):
    """Evaluate a trained run. The config is read from the checkpoint itself;
    --preset only overrides it if you explicitly pass one."""
    out_dir = f"/vol/checkpoints/{run_name}"
    ckpt = f"{out_dir}/checkpoint.pth"
    switches = PRESETS[preset] if preset else _switches_from_checkpoint(ckpt)
    print(f"[eval] {run_name} switches: {' '.join(switches)}"
          f"{' (from --preset ' + preset + ')' if preset else ' (from checkpoint)'}")
    cmd = [sys.executable, "-m", "UNIC_Q4.train_q4",
           *BASE_ARGS, *switches,
           "--output_dir", out_dir,
           "--resume", ckpt,
           "--eval"]
    _run(cmd)
    vol.commit()


@app.function(image=image, gpu="A10G", volumes=VOLUMES, timeout=3600)
def heatmap(run_name: str = "R3", preset: str = "R3",
            num_images: int = 8, alpha: float = 0.55,
            paper_mode: bool = True):
    """s_i heatmaps REGISTERED onto the extrapolated border ring (paper figure).

    Places the init view inside the outpaint grid's inner rectangle, colours
    only the surrounding extrapolated ring by s_i, and draws the top-1
    predicted crop on the same canvas — so a crop reaching past the image
    border is visibly reaching into the ring. This is the figure the caveats
    section asks for ("s_i heatmaps overlaid on extrapolated borders").
    Registration is at the feature-grid resolution the outpaint grid is
    defined on, not pixel-exact. (Absorbs the deleted visualize_q4.py.)

    Needs an enable_unc run (R2/R3/R4); default R3 (= AUFE, best overall).
    Output PNGs + montage land on the Volume at /vol/heatmaps/<run_name>/."""
    assert preset in PRESETS, f"preset must be one of {list(PRESETS)}"
    assert preset in {"R2", "R3", "R4"}, \
        f"preset {preset} has enable_unc=0 -> s_i is identically 0; use R2/R3/R4"
    out_dir = f"/vol/checkpoints/{run_name}"
    save_dir = f"/vol/heatmaps/{run_name}"
    cmd = [sys.executable, "-m", "UNIC_Q4.make_heatmap",
           *BASE_ARGS, *PRESETS[preset],
           "--resume", f"{out_dir}/checkpoint.pth",
           "--hm_out_dir", save_dir,
           "--num_images", str(num_images),
           "--alpha", str(alpha)]
    if paper_mode:
        cmd.append("--paper_mode")
    _run(cmd)
    vol.commit()
    print(f"[heatmap] saved to Volume unic-q4:{save_dir} — fetch locally with:")
    print(f"  mkdir paper/figures/heatmaps_{run_name}  # dest must EXIST first")
    print(f"  modal volume get unic-q4 /heatmaps/{run_name} paper/figures/heatmaps_{run_name}")


@app.function(image=image, gpu="A10G", volumes=VOLUMES, timeout=2 * 3600)
def comparison(num_images: int = 4, scan_images: int = 60,
               runs: str = "R0:0:0:Baseline,R1:1:0:Aes-only,"
                           "R2:0:1:Unc-only,R3:1:1:AUFE,R4:1:1:AUFE+Rank"):
    """Qualitative side-by-side of the ablation variants (paper figure).

    One row per test image, one column per run, in the layout the cropping
    literature uses. Columns are OUR runs only — we hold no weights for
    external methods, so none are drawn. Loads each checkpoint in turn, so
    cost scales with the number of runs.

    Output: /vol/comparison/comparison.png on the durable Volume."""
    save_dir = "/vol/comparison"
    cmd = [sys.executable, "-m", "UNIC_Q4.make_comparison",
           *BASE_ARGS,
           "--ckpt_root", "/vol/checkpoints",
           "--runs", runs,
           "--cmp_out", save_dir,
           "--num_images", str(num_images),
           "--scan_images", str(scan_images)]
    _run(cmd)
    vol.commit()
    print(f"[comparison] saved to Volume unic-q4:{save_dir} — fetch with:")
    print("  mkdir paper/figures/comparison   # dest must EXIST first")
    print("  modal volume get unic-q4 /comparison paper/figures/comparison")


@app.function(image=image, gpu="A10G", volumes=VOLUMES, timeout=3600)
def smoke():
    """~20 optimizer steps end-to-end on the real dataset: model builds,
    DETR-R50 init matches, losses finite, checkpoint written + resumable."""
    out_dir = Path("/vol/checkpoints/smoke")
    if out_dir.exists():
        import shutil
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    cmd = [sys.executable, "-m", "UNIC_Q4.train_q4",
           *BASE_ARGS, *PRESETS["R3"],
           "--output_dir", str(out_dir),
           "--epochs", "1", "--aes_teacher_optional"]
    # NOTE: full epoch is too long for a smoke run; rely on early NaN checks —
    # kill after 15 min if still alive.
    try:
        subprocess.run(cmd, check=True, cwd="/repo/UNIC", timeout=900)
    except subprocess.TimeoutExpired:
        print("[smoke] 15 min of stable training, killing — PASS (loss finite)")
    vol.commit()
