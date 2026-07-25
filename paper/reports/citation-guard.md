# Citation Audit Report — AUFE-Q4 (paper 034)

- Pass 1: 2026-07-20 · **Pass 2: 2026-07-23** (this document) · Worker:
  gobal-orchestrator / citation-guard
- Target: `paper/main.tex` + `paper/references.bib` · Style: IEEEtran (numeric, by appearance)
- Pass 2 scope: the author asked for **per-equation provenance** — every formula in the
  manuscript must name where it comes from, with no invented sources.

## Summary (after pass 2)

| Metric | Count |
|--------|-------|
| Total in-text citation keys | 13 |
| Total reference list entries | 13 |
| Verified online this session (pass 2 additions) | 7 / 7 |
| Suspected fabricated entries | 0 |
| Orphan in-text | 0 |
| Orphan reference | 0 |
| Missing DOI | 3 (Kendall & Gal NeurIPS'17, CLIP PMLR'21, Tang et al. arXiv preprint — no CrossRef DOI exists; arXiv IDs recorded) |
| Retracted sources | none flagged (screening limited to what is look-up-able) |
| Self-citation ratio | 0% |

## Per-equation provenance map (the deliverable of this pass)

| Eq. | Object | Source now cited in text | Tag |
|---|---|---|---|
| (1) $\mathcal{L}_{extra}$ | UNIC extrapolation loss + EMA virtual GT | `unic2023` (loss), `he2022mae` (masked-image-modelling recipe the neck follows), `girshick2015fastrcnn` (smooth-$\ell_1$/Huber residual) | [cited] |
| (2) $a_i = H_{aes}(z_i)$ | aesthetic descriptor + its teacher | `schuhmann2022aestheticpredictor` (the actual checkpoint used: `sac+logos+ava1-l14-linearMSE`), `radford2021clip` (CLIP ViT-L/14 backbone), `murray2012ava` (AVA, the head's training data), `tang2026aestheticfield` (precedent for distilling an *intermediate* layer into a compact 32-d embedding) | [cited] + [design] for patch-level use |
| (3) $\mathcal{L}_{ext}^{AU}$ | heteroscedastic NLL | `kendall2017uncertainty` (loss form), `girshick2015fastrcnn` (inner residual) | [cited] form, [design] application |
| (4) $r_i$ | dual residual | same as (1) and (3) | [cited]/[design] |
| (5) gate $\sigma(\alpha(-s_i)+\beta)$ | uncertainty gate | none — stated as our design choice | **[design]**, explicitly labelled |
| (6) $\mathcal{L}_{rank}$ | pairwise hinge on MOS | `zeng2020gaic` (MOS ranking on grid anchors), `lee2019pairwise` (pairwise comparison as aesthetic training signal), `rezatofighi2019giou` (GIoU used for the crop→query assignment) | [cited] |
| (7) $\mathcal{L}^{Q4}$ | total objective | composition of the above | — |
| $s_i^\star = \log r_i$ | stationary point | derived in place, sanity-checked | **[derived]** |
| $\mathrm{Acc}_{K/N}$ ($\epsilon$) | evaluation metric | `zeng2020gaic`, `unic2023` (notation and percentage scale) | [cited] |

The gate (5) deliberately carries **no** citation: inventing a source for a heuristic we
chose ourselves would be exactly the failure this audit exists to prevent.

## Online verification log — pass 2 additions (2026-07-23)

| Key | Verified via | Result |
|---|---|---|
| `girshick2015fastrcnn` | CrossRef API | Fast R-CNN, ICCV 2015, pp. 1440–1448, DOI 10.1109/ICCV.2015.169 — CONFIRMED |
| `rezatofighi2019giou` | CrossRef API | Generalized IoU, CVPR 2019, pp. 658–666, DOI 10.1109/CVPR.2019.00075 — CONFIRMED |
| `he2022mae` | CrossRef API | Masked Autoencoders Are Scalable Vision Learners, CVPR 2022, pp. 15979–15988, DOI 10.1109/CVPR52688.2022.01553 — CONFIRMED |
| `lee2019pairwise` | CrossRef API | Lee & Kim, ICCV 2019, pp. 1191–1200, DOI 10.1109/ICCV.2019.00128 — CONFIRMED (page 1191 also matches the PDF held locally in `papers/004_*.pdf`) |
| `murray2012ava` | CrossRef API | AVA, CVPR 2012, pp. 2408–2415, DOI 10.1109/CVPR.2012.6247954 — CONFIRMED |
| `tang2026aestheticfield` | arXiv API (`export.arxiv.org`) | arXiv:2602.20363, 5 authors, submitted 23 Feb 2026 — CONFIRMED. Flagged in the entry as a **preprint, not peer-reviewed**. |
| `schuhmann2022aestheticpredictor` | GitHub repository fetch | Repo `christophschuhmann/improved-aesthetic-predictor` exists; provides a linear MLP head over CLIP embeddings, checkpoints include `sac+logos+ava1-l14-linearMSE` (the exact file `UNIC_Q4/precompute_teacher.py:42` downloads); README names AVA as training data. **No accompanying paper** — cited as a code release, stated as such in the entry. |

Pass 1 entries (`unic2023`, `zeng2020gaic`, `carion2020detr`, `meng2021conditionaldetr`,
`kendall2017uncertainty`, `radford2021clip`) were verified 2026-07-20 and are unchanged.

## Claims corrected during this pass

1. The manuscript described the aesthetic teacher only as "a LAION-aesthetic predictor".
   The code actually downloads `sac+logos+ava1-l14-linearMSE.pth`, a head trained on
   **SAC + logos + AVA1** — not on LAION-Aesthetics. The text now names the checkpoint and
   cites AVA, which is what the head was actually trained on. This was an imprecision, and
   a reviewer who checked the repo would have found it.
2. An internal note claimed paper 008 compresses "a VEN intermediate layer to 32-d". The
   PDF says it distils an intermediate layer of a pretrained aesthetic teacher into a
   **32-dim** embedding (versus a 512-dim teacher feature) and names a DPT head, not VEN.
   The manuscript therefore cites only what the source states: intermediate-layer
   distillation into a compact 32-d embedding.

## Not done / limits (stated, not implied)

- Retraction screening was not run against a retraction database; entries are recent
  venue papers with live DOIs, but "no retraction" is **not** claimed.
- `tang2026aestheticfield` is a February 2026 preprint. Citing it as *concurrent work* is
  accurate; it must not be described as peer-reviewed.

## Handoff

→ `style-humanizer` (done, same date) → `ieee-q1-devil-advocate` re-run recommended: its
2026-07-20 review listed the missing $\mathrm{Acc}_{K/N}$ metric as the #1 blocker, and
that blocker is now resolved.
