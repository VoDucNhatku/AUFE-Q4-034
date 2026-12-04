# AUFE spatial development pilot

Paper/project: AUFE rescue. Worker: experiment / code-senior. Date: 2026-12-04.
Source: the assessed [protocol](plan-aufe-rescue.md) and pinned UNIC submodule.

## What is implemented

A separate development path now implements an active 256-to-32 projection and 288-to-256
fusion on all visible/extrapolated tokens. A/V/O share that path. Original raw-memory EMA
extrapolation and composition losses remain. No uncertainty, ranking or LAION predictor
is added. U construction is supported, but the released trainer deliberately permits only
seed101 and at most five development epochs; it cannot launch the final paper grid.

The notebook compares A/O, five epochs each, effective batch16, float32. It stops after
one completed A calibration epoch before the operator enables the remaining nine epochs.
That stop does not change the five-epoch checkpoint contract. A interrupted epoch restarts
from the last completed boundary. Both arms load the same saved initial weights.

The data path audits the mounted archive, released training-view membership, annotation
schema, images, source IDs, and exact eligible-training RGB duplicates. It derives a fixed
source-grouped development split from eligible training sources. Empty training-view files
are recorded before the split; missing evaluation predictions fail. All development views
are evaluated, averaged within source, then averaged across sources.

Only identity metadata is read from the official test annotations; no official test metric
or test-based selection occurs. Near-duplicate detection and train/test pixel duplicate
checks remain incomplete. This is a development pilot, not a final data audit or a full
published-protocol reproduction.

The teacher uses a resolved immutable CLIP ViT-L/14 revision plus actual tensor hash.
Full-frame anisotropic bicubic224 resize, post-layernorm patch tokens, train-only32D PCA
and scaling, separate original/flipped caches, center-valid bilinear targets, matched
V/O sampling and zero-support retention follow the current proposed contract. PCA uses
the randomized solver with a fixed seed; the actual matrices and hashes are saved.

Metrics include strict Acc1/5 and Acc1/10 at IoU0.85 and0.90, continuous maximum IoU to
the same top-five MOS set, and IoU to the single best-MOS crop. Ties use ascending
annotation/query IDs, with tie flags retained. Predictions record checkpoint/config hashes.
Checkpoints include model, EMA, optimizer, scheduler and Python/NumPy/CPU/CUDA/sampler/loader
RNG state. Run contracts lock source hashes, data, teacher, initialization and settings.

## Implementation deviations recorded before running

- Integer mask-prefix sums replace float CUDA cumsum in the pilot's sine positions.
  CPU fixtures match upstream positions exactly. This avoids a documented incompatibility
  between CUDA floating cumsum and deterministic mode; CUDA behavior is not locally tested.
- Resize explicitly rounds the non-short dimension to stride32 even when the short edge
  already equals the selected scale. Upstream's early return otherwise permits non-grid
  dimensions. This controlled transform correction applies to every pilot arm.
- One source supplies one deterministically selected training view per epoch. This is a
  stated development sampling policy, not bitwise replication of the released sampler.
- No mixed precision. The Colab CUDA torch/torchvision pair is retained, with actual
  versions recorded. The direct supporting dependencies are pinned.

## Verification actually executed

`python -m UNIC_Q4.tests.test_spatial_pilot`: **9 tests passed** on CPU with
torch2.12.0+cpu, torchvision0.27.0+cpu, NumPy2.4.6, SciPy1.17.1, einops0.8.1,
ema-pytorch0.7.7 and Pillow12.2.0.

The fixtures cover lattice alignment/non-square crops, eligible support and isolated RNG,
active task/auxiliary gradients, identity equivalence to the original transformer,
actual UNIC transforms and criterion with a small injected backbone, missing-ID/actual-count
evaluation, exact threshold/tie handling, grouped manifest creation/duplicate failure,
already-scaled non-grid crops, integer positions, trailing partial accumulation, and
epoch-boundary resume with dropout/optimizer/sampler state.

These are synthetic correctness checks. They are not real-data training or model-performance
evidence. Independent Astra code review identified the CUDA cumsum, resize early-return and
untracked-source provenance issues; the implementation and fixtures address those findings.

Not executed by the author: actual archive inspection, public annotation/weight downloads,
CLIP extraction, real-data GPU smoke test, CUDA training/resume, Colab resource measurement,
Drive checkpoint round trip, or any efficacy comparison. The notebook performs the first
operational checks in the owner's runtime and stops on failed preconditions.

## Opening and operating

Open [the Colab notebook](https://colab.research.google.com/github/VoDucNhatku/AUFE-Q4-034/blob/main/notebooks/aufe-spatial-pilot-reproduce.ipynb).
Choose a GPU runtime, mount the owner's Drive and run cells in order. If archive discovery
is ambiguous, set `ARCHIVE_PATH`. After the A calibration epoch, inspect memory/time and
Colab's observed compute-unit burn rate before enabling `RUN_REMAINING`.

If Colab uses a different Google account, its mounted My Drive may not contain the owner's
ZIP. Share the ZIP with the training account as Viewer, then make a copy into that account's
My Drive and set `ARCHIVE_PATH` to the copy. Alternatively, enter the private file link in
`ARCHIVE_DRIVE_URL` and authenticate an account with read access; the notebook streams a
read-only Drive API download into runtime storage and checks size/checksum/ZIP format.
Do not set both archive fields. Public sharing is not required. A Shared with me entry or
shortcut is not assumed to be discoverable by recursive mounted-path search.

Archive-selection fix2026-12-04: the old error conflated zero and multiple matching files.
Missing files now explain mounted-account access; multiple matches report selectable paths.
Eight CPU archive-selection/parser/generated-helper tests pass, and the rebuilt notebook's
nine code cells parse with valid nbformat and empty outputs. Actual Colab authentication,
private Drive API download, scopes/ACLs and cross-account mounting remain untested here.

Runtime time/cost estimates are unmeasured before calibration. No statement that400 units
or the remaining day is sufficient has been established. A100 is preferred when available;
allocation is controlled by Colab. If the batch does not fit, change both arms consistently
under a new run name. Do not change only O or continue a different configuration in an old directory.

Rebuild the notebook with `tools/build_spatial_colab.py --builder <experiment/scripts/nb_builder.py>
--revision <published-code-commit>`. It uses the required notebook builder and overrides its
generic reproduction header so the pilot is not mislabeled as a successful reproduction.

No paper submission, trained superiority, novelty clearance or acceptance prediction is claimed.

Build verification: the generated notebook has16 cells, including9 Python code cells. Nbformat
validation and AST parsing of every code cell passed; execution counts and outputs are empty.
The runtime source is pinned to `27e11addf389ee0715f4d3262e8a99102699737a`, with the upstream
submodule pinned separately. Astra's notebook review also caught the zero-support smoke-test
assertion and calibration timing on resume; these are handled explicitly, with persisted timing
and an estimate based on the number of incomplete epochs.

Calibration bottleneck update 2026-12-05 (`pilot-v2-seed101`): observed Tesla T4 execution of
`pilot-v1-seed101` recorded 1,770 audited sources (`1,593` train, `177` dev = `32,275` views),
`371.3s` CLIP cache extraction, `7.79 GiB` peak VRAM, `847.0s` (`14.1m`) training in A epoch 0,
and `6,931.1s` (`115.5m`) spent evaluating all `32,275` dev views after epoch 0. Runtime commit
`27e11addf389ee0715f4d3262e8a99102699737a` evaluates all `32,275` dev views only on final epoch 4
(with a 128-view throughput benchmark on calibration epoch 0), caches the active dev source RGB
and skips unused full-image resize/normalize on dev (`11` spatial contract tests + `8` archive
tests pass on CPU, including bitwise equivalence of dev crops and boxes). `MICRO_BATCH=2` and
`ACCUMULATION=8` are locked because upstream `loss_tokens` sums over micro-batch examples.
