# Q1/Scopus Devil's Advocate Review — AUFE-Q4 (paper 034)

### Reviewer Summary
| Metric | Value |
|--------|-------|
| Declared target | Scopus conference / Q4 (ledger C-005), NOT Q1 |
| Review date | 2026-07-20 |
| Overall disposition | **Major revision** (blocked by one missing headline metric; claims themselves are calibrated) |

I review against the **declared** band. Judged as a Q1 TPAMI submission this is a
straight reject (T1 recipe, single-dataset, proxy metrics); the author does not claim
Q1, so the operative question is whether the draft stays within T1/Q4 and whether any
number is overstated. It largely does — with one hard blocker.

### 1. Novelty Assessment
- Position: extends UNIC~\cite{unic2023} feature extrapolation with two small heads
  (aesthetic, uncertainty) + a gate + a pairwise ranking loss. No architectural change.
- Closest prior: UNIC (same extractor/decoder), Kendall--Gal heteroscedastic NLL (loss
  form reused verbatim), GAIC ranking loss (reused).
- Novelty tier: **T1 (recipe)** — matches ledger C-005 exactly.
- **Ledger cross-check: PASS.** The manuscript nowhere claims a new module, paradigm,
  reformulation, SOTA, or "first to". Abstract/Intro/Conclusion phrase the contribution
  as a "lightweight/recipe-level extension" and report "consistent box-regression
  improvement" — a T1-appropriate claim. No claim exceeds the ledger tier.
- Verdict for target band: **PASS** (T1 is defensible at Scopus/Q4; would FAIL at Q1).

### 2. Ablation Study Check
- R0--R4 breakdown present, isolates aesthetic / uncertainty / ranking. **Adequate for T1.**
- Baseline sanity: identity-init makes step-0 ≡ baseline — a genuinely strong sanity
  argument, better than most Q4 papers. PASS.
- **REJECT — single run per configuration.** No seeds, no confidence intervals, no
  significance test. A 0.0057 class-error gap (R1 vs R0) is within plausible seed noise
  and cannot be called an improvement without ≥3 seeds. Applies to every delta claimed.
- **REJECT — the headline field metric is absent.** GAICD is a *ranking* benchmark; its
  currency is $\mathrm{Acc}_{K/N}$ at IoU thresholds. The paper reports `loss_bbox`,
  `loss_giou`, `class_error` — training proxies, not the metric reviewers compare across
  cropping papers. Currently marked [TODO]. **As-is the paper cannot state a cropping
  improvement in the field's own terms.** This is the #1 blocker even for Q4.

### 3. Reproducibility & Experimental Rigor
- Dataset (1939/349 init-view subset), effective batch, epochs, GPU, LR grouping, ramp,
  identity-init all stated. Reproducibility: PASS on config completeness.
- **REJECT — statistical rigor absent** (see §2: no seeds/CI/test). This is the single
  most repeated Q4 reviewer complaint and it applies here.
- **REJECT — subset justification is thin.** "init-view subset (1939/349)" is stated but
  the paper must show the subset is not cherry-picked easy cases; report how the subset's
  MOS distribution compares to full GAICD, or a reviewer will suspect selection bias.

### 4. Theoretical / Mathematical Soundness
- Heteroscedastic reduction ($\lambda_a=0, s=0 \Rightarrow r$) and stationary point
  $s^\star=\log r$ are correct and carry the right provenance tags. PASS.
- Minor: Eq. (residual) uses $a^{out}_i$ (EMA aesthetic target) but the text derives the
  teacher from a *frozen LAION predictor*, not the EMA branch. Clarify whether the
  aesthetic target is EMA-propagated or teacher-fixed — as written the two descriptions
  can be read as inconsistent. **Address before submission.**

### 5. Rejection Pattern Analysis
What a reviewer rejects as-is:
1. No $\mathrm{Acc}_{K/N}$ — cannot compare to any cropping baseline (desk-reject risk).
2. Single-run ablation, no significance — every delta is contestable.
3. Full model (R4) does NOT beat baseline on classification; the "win" is a proxy loss.
4. Single dataset (no FLMS) — generalisation unproven.
5. No qualitative evidence the uncertainty $s_i$ behaves as claimed (heatmap [TODO]).
6. Aesthetic teacher used off-distribution at patch level — R1's gain unexplained mechanistically.

Disposition: **Major-revision-likely at Q4** — the claims are honest and tier-correct,
but three ledger C-005 "top-of-band" conditions (Acc metric via full eval, FLMS,
$s_i$ heatmap) are unmet and marked [TODO]. Filling the [TODO]s is what converts this
from "honest but thin" to "acceptable Q4". No % given (unverifiable).

### Hard Questions (must address before submission)
1. Report $\mathrm{Acc}_{1/5}$, $\mathrm{Acc}_{1/10}$ for R0--R4 — without it, what is the
   cropping contribution measured in the benchmark's own metric?
2. Run ≥3 seeds; are the box-regression gains outside seed variance?
3. Is the aesthetic target EMA-propagated ($a^{out}$) or teacher-fixed? Eq. vs text.
4. Does R4 beat R0 on ANY ranking metric, or only on proxy losses?
5. Show the init-view subset is representative of GAICD (MOS distribution).

### Ledger consistency verdict
**No REVISION to C-005 required.** The manuscript's claims sit at or below the recorded
T1 / Scopus-Q4 tier. The gaps above are *evidence* gaps (unrun experiments), not
*overclaims* — correctly represented as [TODO], consistent with paper-writing-integrity
§3.

### Handoff
→ **self-evaluator**: final gate. Note the #1 blocker (Acc metric) is a data-collection
task, not a writing defect.
