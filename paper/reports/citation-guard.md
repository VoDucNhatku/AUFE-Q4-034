# Citation Audit Report — AUFE-Q4 (paper 034)

- Date 2026-07-20 · Worker: gobal-orchestrator / citation-guard
- Target: `paper/main.tex` + `paper/references.bib` · Style: IEEEtran (numeric, by appearance)

## Summary
| Metric | Count |
|--------|-------|
| Total in-text citation keys | 6 |
| Total reference list entries | 6 |
| DOI verified online / unverified | 6 / 0 (all verified; 2 are DOI-less proceedings) |
| Suspected fabricated entries | 0 |
| Orphan in-text | 0 |
| Orphan reference | 0 |
| Format errors (auto-corrected) | 1 (GAIC year 2020→2022, early-access noted) |
| Format errors (flagged) | 0 |
| Missing DOI | 2 (Kendall&Gal NeurIPS'17, CLIP ICML/PMLR — no CrossRef DOI exists; arXiv IDs supplied) |
| Retracted sources | 0 checked (none flagged) |
| Self-citation ratio | 0% |
| Sources last 5 years | 4/6 (67%) — UNIC'23, ConditionalDETR'21, CLIP'21, GAIC'22; DETR'20 & Kendall'17 older but foundational |

## Online verification log (this session)
| Key | Verified via | Result |
|---|---|---|
| unic2023 | IEEE Xplore + arXiv 2309.12042 | Liu, Xiaoyu et al. (7 authors), **ICCV 2023** — was UNVERIFIED, now CONFIRMED |
| zeng2020gaic | CrossRef | TPAMI **44(3):1304–1319**, DOI 10.1109/TPAMI.2020.3024207, pub 2022 (early access 2020) |
| carion2020detr | CrossRef | ECCV 2020, pp 213–229, DOI 10.1007/978-3-030-58452-8_13 |
| meng2021conditionaldetr | CrossRef | ICCV 2021, pp 3631–3640, DOI 10.1109/ICCV48922.2021.00363 |
| kendall2017uncertainty | arXiv 1703.04977 + dblp | NeurIPS 2017; no CrossRef DOI (proceedings) — arXiv ID recorded |
| radford2021clip | WebSearch corroboration + arXiv 2103.00020 | ICML/PMLR 139:8748–8763; no CrossRef DOI — arXiv ID recorded |

## Corrections Made
| # | Location | Error | Correction |
|---|----------|-------|-----------|
| 1 | Ref unic2023 | author/venue were `[unverified]` placeholders | Filled 7 verified authors + ICCV 2023 |
| 2 | Ref zeng2020gaic | year 2020, no DOI/pages | year 2022 (early-access 2020 noted), DOI + 44(3):1304–1319 |
| 3 | Refs detr/condDETR | no DOI/pages | DOIs + page ranges added |
| 4 | Refs kendall/clip | no ID | arXiv IDs added; marked DOI-less proceedings (correct, not a defect) |

## Flagged for Review
None CRITICAL. Note: `radford2021clip` stands in for the LAION-Aesthetics predictor
(the method distils from a LAION-aesthetic head built on CLIP). If a distinct
LAION-Aesthetics technical reference is desired, add it — otherwise CLIP is the
correct upstream citation for the descriptor. Author decision, not a fabrication.

## Synthesis Quality (Related Work sub-scan)
| # | Pattern | Location | Verdict |
|---|---------|----------|---------|
| — | serial "A said X [1]. B said Y [2]." | Related Work | NOT present — paragraphs are grouped by theme (cropping/uncertainty/aesthetics/backbone) and each positions AUFE against the cited line of work. PASS. |

## Handoff
→ **style-humanizer**: calibrate prose under meaning-preservation invariant §4 (numbers,
math, citation attachment, claim strength must NOT drift). No orphan/fabrication debt
carried forward.
