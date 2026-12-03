# AUFE Evidence and Experiment Implementation Plan

> **Goal:** Determine whether spatial CLIP-feature supervision improves UNIC, and whether allocating that supervision outside the initial view is preferable to allocating it inside.
> **Architecture:** Preserve UNIC's composition and EMA extrapolation objectives. A common auxiliary projection and fusion processes both visible and extrapolated tokens in A/V/O; only the positions receiving the additional loss differ.
> **Tech Stack:** Existing PyTorch/torchvision UNIC implementation, frozen CLIP ViT-L/14, training-only PCA, JSONL predictions, Google Colab GPU.

Date: 2026-12-03; implementation update2026-12-04. Status: **protocol independently challenged; separate development implementation CPU-tested, no real-data GPU run.** The owner requested same-day work, replacing the earlier four-day planning assumption. This records concrete design and evidence; it does not certify that twelve complete trainings fit the available time. See [pilot implementation and limits](colab-pilot.md).

## Global constraints

- Current training source: 170561250510ccac4c371fc726bf13a6a9056a8c; upstream submodule d7ffa6147322d28d2e7acff18bea03bca5c9131b.
- All entries below are planned work unless explicitly marked observed. No fresh GPU result, baseline reproduction, statistical significance, novelty verdict, or acceptance prediction exists.
- Do not reuse historical R0-R4 values as fresh runs. Their checkpoints/raw ablation logs have not been recovered.
- Remove uncertainty, ranking and LAION-specific aesthetic interpretation from the proposed experiment. Preserve legacy sources/results as history.
- Never select variants, seeds, checkpoints, thresholds or source-image subsets using test outcomes. The historical test is already exposed; disclose this.
- No full-view image or CLIP teacher may enter the student's inference path.
- Synthetic code probes establish possible source behavior, not historical prevalence or downstream gains.
- Documents and experiment metadata must be English. Do not publish account paths, private Drive links, tokens, reviewer correspondence or datasets.

## 1. What changed after reading prior work

UNIC already supervises outside-view features with a full-view EMA teacher (Section 3.3, equations 6-7). CAE v2 already studies visible versus masked CLIP-target supervision (Sections 2.1-2.3; Table 1), and MILAN also predicts spatial CLIP targets (Section 2.2, equation 1). Therefore neither outside-view prediction, frozen CLIP targets, spatial correspondence nor a training-only teacher is a new general principle.

The limited proposed delta is a controlled comparison of **where an additional compressed CLIP target helps an existing unbounded composition model**, beyond its own EMA targets and added adapter capacity. This is an application-level experimental question. Its usefulness and publication novelty remain unestablished.

The new U/A/V/O grid supersedes the earlier U/A/G/L and U/A/S/G proposals. V is a stronger main control than a deliberately corrupted target. S may be an optional development diagnostic, never an additional claim selected after test access.

Independent critique: [assessment](assess-aufe-rescue.md). Primary sources and reading limits: [source register](research-sources.md).

## 2. Hypotheses and result-dependent language

| ID | Planned contrast | Claim permitted only if supported | Counterexample / limit |
|---|---|---|---|
| H1, primary | O minus A | Enabling the specified outside-view auxiliary objective improves crop recommendation beyond the active adapter alone. | O>A does not show CLIP is uniquely useful or that actual unseen content is recovered. |
| H2, contextual | O minus U | The complete extension improves the reproduced original system under the stated matched budget. | O>A but O<=U is not an improvement over UNIC. |
| H3, planned secondary | O minus V | Outside-only allocation outperforms visible-only allocation under this architecture, target, sampling and fixed loss weight. | Different predictability or competing gradients can explain O>V; it is not proof of a unique semantic mechanism. |
| I1, implementation | inference without teacher/cache | The teacher is required only during training. | This is a deployment property, not independent research novelty; report adapter overhead. |

If O>A and O approximately equals V, report generic auxiliary supervision with no established location advantage. If O>V but O<=A, visible supervision may simply be harmful. If O<=U, do not advertise a better UNIC. If outcomes are uncertain, report uncertainty rather than forcing a binary success.

The **proposed internal practical gate is +2 percentage points in the mean of paired seed differences** on primary Acc1/5 at epsilon0.85 for both O-A and O-U, with all three paired seed differences positive as a separate condition. This is a chosen project decision rule, not a venue requirement, power calculation or significance certificate. It may not be relaxed after final test results. Smaller/variable effects remain eligible to be reported as limited observations, without a strong improvement claim.

## 3. Frozen candidate grid

| Arm | Student forward path | Additional CLIP loss |
|---|---|---|
| U | Original UNIC, unchanged | None |
| A | Shared 256-to-32 head plus 288-to-256 fusion on visible AND outside tokens | Zero |
| V | Identical to A | Valid visible token centers only |
| O | Identical to A | Valid outside token centers only |

Three fresh paired training seeds: 42, 43, 44. Run every arm from new matched initialization. Old seed42 results are excluded. A separate development pilot uses seed101 and is not pooled into final results.

A/V/O must share the entire active path. The old insertion touches only border tokens; toggling legacy flags is insufficient to implement this grid. Preserve raw features for original UNIC EMA reconstruction loss; feed fused features to the composition decoder. Inspect gradients by objective and by module. Identity-initialized fusion can legitimately give the auxiliary head zero composition gradient at step0; the executed legacy proxy gives a nonzero gradient after an optimizer update. Distinguish this from a permanently disconnected branch.

### Candidate numerical settings: design choices, not measured optima

- 50 epochs; LR drop at epoch30; final epoch49 checkpoint for all arms. This follows the released training script's epoch schedule, while avoiding test-based checkpoint selection.
- AdamW, decoder LR0.0001, backbone LR0.00001, auxiliary/fusion LR0.0001. The auxiliary LR is a proposed choice, not validated by the old runs.
- One-GPU candidate: micro-batch2, accumulation8, effective batch16. The released script uses two processes with default per-process batch8. Accumulation is a controlled implementation choice, not a claim of bitwise reproduction of distributed training.
- Fixed auxiliary weight1.0; SmoothL1 averaged over selected tokens/channels and then images. No separate test-tuned weights for V/O.
- Shared upstream settings otherwise retained and serialized. Device-dependent precision, micro-batch and accumulation must be frozen before the final grid and identical across arms.
- Do not shorten one arm or mix partial and completed schedules. A changed schedule creates a new protocol version for every arm.

## 4. Teacher and geometry specification

Candidate teacher: frozen CLIP ViT-L/14. Record its immutable revision and actual weight hash before extraction; a model name alone is insufficient.

Use the final vision-block patch tokens, excluding CLS, with the checkpoint's post-layer normalization. Do not apply the LAION predictor. Fit a 32-component PCA and per-channel standardization on a deterministic training-only sample of at most200 source images, using a standard-deviation floor of0.000001. Preserve image IDs and matrix/statistics hashes. Stop on nonfinite or collapsed targets.

Use a documented full-frame anisotropic resize to224x224, rather than silently center-cropping. It preserves source coverage but distorts aspect ratio: disclose this limitation. Cache both original and horizontally flipped full-image orientations separately. Do not assume flipping a contextual feature grid equals recomputing CLIP on a flipped image.

Map student token centers through the actual source-image/view/resize transform to teacher coordinates. Store the transform, orientation and valid support. Use pixel-edge coordinates for the image domain: [0,W] by [0,H]. CLIP's16x16 lattice has centers14*(j+0.5),14*(i+0.5) in the224x224 resized domain. Sample this feature lattice bilinearly with align_corners=True and normalize each coordinate against the center interval[7,217]. Exclude positions outside that interval; do not silently clamp them to edge targets. Use bicubic image resizing with the pinned processor's normalization, separately from bilinear feature sampling. Orientation must be included before mapping. Synthetic fixtures must verify these conventions, including the omitted outer half-patch strip. A center-valid target does not mean a pure local receptive field; CLIP tokens carry global context.

For each training sample, let nV and nO be the eligible visible/outside center counts. Select k=min(64,nV,nO) without replacement in each region using isolated deterministic RNG. If k=0, both V/O receive zero auxiliary loss for that sample; retain its original task losses and retain it in evaluation. Report eligibility/coverage and do not drop samples from just one arm. Equal sample counts and normalization do not equalize target difficulty or gradient influence.

The teacher may see the source's full view for TRAINING images. It must not be fitted on validation/test images or queried during student evaluation.

## 5. Data and evaluator contract

1. Inspect the mounted archive and annotation files: archive hash, image/annotation IDs, actual split sizes, initial-view files, crop scores and missing/corrupt files.
2. Verify disjoint source-image IDs across train/development/test, including all initial views and exact/near duplicates. Preserve official test membership. If no valid official development views exist, derive development from training source images only.
3. Training-only PCA/scaling must use training after development exclusion.
4. Reproduce baseline metrics from saved per-image predictions. Label matched limited/protocol reproduction precisely; published full-GAICD values are contextual until splits and evaluation agree.
5. Replace the legacy fixed denominator349 in the NEW evaluator with actual evaluated counts. Preserve legacy source for auditing; do not rewrite its historical numbers.
6. Emit one prediction record per evaluated view with source_image_id, view_id, seed, arm, checkpoint hash, predicted crop/score, reference IDs and IoU values. Aggregate multiple views within source image before image-bootstrap inference; explicitly record the estimand.
7. Primary: Acc1/5 with strict IoU>0.85, highest-confidence predicted crop, top-five MOS reference crops. Planned secondary: other three official operating points, continuous max-IoU to the SAME top-five set, and IoU to the single best-MOS crop.
8. Freeze deterministic tie handling and crop IDs; log ties. Compare fixtures against upstream when no ties exist and disclose any tie-policy difference. Missing prediction IDs, malformed boxes or insufficient reference annotations FAIL evaluation/release. Never silently remove a failed sample and improve the denominator. Every arm must match the same locked evaluation ID manifest exactly.
9. Mean/std across seeds uses sample standard deviation. Report each paired delta. A paired source-image bootstrap with10000 resamples draws the SAME source IDs simultaneously across every arm and seed, retaining all associated views, then computes the paired seed-mean difference. It estimates sampling variability CONDITIONAL on the trained seeds; it does not replace training replication. Do not treat3*N records as independent. Three pairs allow only eight sign assignments: do not claim distribution-free seed-level p<0.05.
10. Independent compatible test data would strengthen external validity. GAICD and FLMS have different annotations/protocols; do not append FLMS as if it supplied the same top-five acceptance metric. No cross-dataset or real-camera claim without corresponding evaluation.

## 6. Execution tasks and acceptance

The file paths below are implementation targets, not claims that these modules already exist. No nonexistent CLI is represented as executable.

| Task | Files / interface | Action and observable acceptance |
|---|---|---|
| T0 evidence, DONE | tools/audit_legacy_mechanisms.py; notes/evidence/legacy-mechanisms.json | Run the portable CPU audit. Exit0 with source hashes and scope limits; inspect output. This does not validate the future architecture. |
| T1 data | tools/audit_dataset.py -> private artifacts/data-manifest.json | Implement archive/ID/view/duplicate checks; fail on missing splits or leakage. Output counts and hashes before teacher extraction. |
| T2 geometry | UNIC_Q4/spatial_targets.py; UNIC_Q4/tests/test_spatial_targets.py | Implement explicit source-to-teacher mapping and center-valid masks. Synthetic non-square, flip, corner, partial-support and zero-support fixtures must pass. |
| T3 targets | UNIC_Q4/precompute_spatial_teacher.py | Implement the exact teacher contract above. Persist revision, image/orientation, preprocessing, PCA/scaling and cache hashes; verify finite rank/variance. |
| T4 common student | UNIC_Q4/spatial_heads.py; UNIC_Q4/transformer_spatial.py | Implement one active all-token projection/fusion for A/V/O; preserve raw original EMA targets. Verify identity behavior and task/auxiliary gradient paths over optimizer steps. |
| T5 loss and trainer | UNIC_Q4/losses_spatial.py; UNIC_Q4/train_spatial.py | Implement A/V/O loss masks, matched k, shared schedule, isolated RNG and complete resume state. Verify zero-support, last partial accumulation and interrupted-resume behavior. |
| T6 evaluator | UNIC_Q4/evaluate_spatial.py; UNIC_Q4/tests/test_evaluate_spatial.py | Implement persisted per-image/view outputs and dynamic counts. All-hit fixtures with counts10 and349 must yield100%; check strict threshold, ties, unequal batch sizes and missing IDs. |
| T7 Colab pilot | notebooks/aufe-spatial-pilot.ipynb | Build using experiment skill's notebook builder. Mount owner Drive privately, verify T1-T6, smoke one batch, then one representative epoch. Record GPU, memory, seconds/epoch, units/hour and cache/save overhead. No final-test selection. |
| T8 paired development | A and O, seed101 | One fixed-weight pilot, five epochs each, development only. Inspect stability and direction; a short pilot cannot prove final superiority. No broad architecture or loss-weight sweep. |
| T9 final grid | U/A/V/O x42/43/44 | Launch only after validity and measured budget gates. Same50-epoch schedule; persist logs, configs, checksums and checkpoints. Interrupted/incomplete runs stay incomplete. |
| T10 claims and writing | notes/experiments.md; notes/claims-ledger.md; future manuscript revision | Freeze final checkpoints; evaluate locked endpoints; apply Section2 language gates. Reconcile every table with raw records; retain adverse metrics. |

Update2026-12-04: development implementations for T1-T7 exist, with9 synthetic CPU contract tests; no actual archive, teacher extraction or CUDA run is verified. The implementation uses source-grouped development, actual-count metrics, shared all-token adapters and a five-epoch-only trainer. Near-duplicate and train/test pixel audits remain pending. T8-T9 remain unexecuted. The legacy trainer and old notebook do not implement this protocol. Before T9, complete the remaining validity checks and serialize the final protocol, exact data/view manifests, teacher/projection/cache versions and all trainer arguments into an immutable experiment configuration; record its hash and code commit. This document alone is not proof that execution was preregistered or correctly frozen.

## 7. Same-day priorities and measured feasibility

Priority order today: publish this assessed protocol and source evidence; implement validity/evaluation contracts; establish private data and Colab access; measure the pilot; run the final grid only if measured resources permit. The calendar cutoff is the owner's local day, 2026-12-03 Asia/Ho_Chi_Minh. An unfinished grid at that cutoff is unfinished, not a paper result.

Owner-reported resources:400 Colab units. Actual GPU allocation, burn rate, data integrity and epoch time are unverified. Available local PyTorch is CPU-only.

Before T9 calculate, from observed values:

- remaining grid time = sum of measured arm epoch times x50 x3, plus cache/evaluation/checkpoint overhead;
- required units = measured GPU-hours x observed units/hour;
- reserve25% of measured time/units for interruptions and evaluation.

Proceed only if the full grid and reserve fit remaining availability. Otherwise publish completed evidence and actual pilot results with their limits; do not silently substitute fewer seeds/epochs into the positive-method claim.

## 8. Rejection-to-evidence map

| Original concern | Correct response in this revision |
|---|---|
| Single-seed gains | Fresh paired replications; raw predictions; separate image and training uncertainty. |
| Ranking degrades performance | Exclude ranking from main method; retain verified collision/cycle counterexamples without asserting historical cause. |
| Global aesthetic teacher used locally | Remove local-aesthetic claim; describe contextual CLIP feature targets and their support precisely. |
| Uncertainty/reconstruction disconnect | Remove uncertainty from proposed method; correct the false inference that composition has no gradient path to the old head. |
| Threshold accuracy improves but best-crop IoU ties | Report continuous max-IoU to the SAME top-five target set alongside best-crop IoU. |
| Unjustified new-head LR | Declare the candidate LR as a design choice, log learning behavior, and keep it identical across matched arms. |

## 9. Before a submission can be called ready

Required: implemented/probed protocol; actual completed runs; auditable data and checkpoint provenance; result-supported narrow claims; accurate source comparisons; venue scope/format check and independent manuscript critique. A second evaluation domain is needed for broad generalization language. Neither model review nor a checklist guarantees correctness or acceptance.

Do not rewrite the existing manuscript as though these experiments have happened. A possible title, ONLY if the outcomes support it, is "Where to Distill? A Controlled Study of CLIP Supervision for Unbounded Image Composition."
