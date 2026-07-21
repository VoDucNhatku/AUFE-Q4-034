# Stage report — paper-submission (draft)

- Paper 034 · AUFE-Q4 · Date 2026-07-20 · Worker: gobal-orchestrator / paper-submission
- Output: `paper/main.tex` (IEEEtran conference), `paper/references.bib`
- Language: English (manuscript) · Format: IEEE conference

## Writing order actually followed (advisor's board)
Results ① → Discussion ② → Method ③ → Conclusion ④ → Related Work ⑤ →
Introduction ⑥ (10/40/40/10) → Abstract ⑦ (~10 sentences, 4 blocks) →
Title ⑧ → References ⑨. The `.tex` file is assembled in standard reading order.

## Grounding (no fabrication)
- All numbers in Table `tab:ablation` copied verbatim from `notes/034-q4-results.md`.
- Method equations from `notes/034-q4-mechanism.md` with provenance tags preserved
  ([cited] Kendall--Gal 2017 & GAIC TPAMI 2020; [design] aesthetic patch teacher, gate,
  fuse; [derived] identity reduction & $s^\star=\log r$).
- Claims capped at ledger C-005 (T1, Scopus/Q4). No SOTA / paradigm claims.

## [TODO] placeholders (aggregated — measurements NOT run)
1. GAICD Acc$_{1/5}$, Acc$_{1/10}$ @ IoU 0.90/0.85 for R0--R4 (§Experiments).
2. FLMS cross-dataset eval of R0 & R4 (§Experiments) — a C-005 top-band condition.
3. Qualitative $s_i$ heatmaps (§Experiments) — a C-005 top-band condition.
4. Author list / affiliation / email (title block).

## References — ALL tagged UNVERIFIED
7 entries in `references.bib`, each with `note = UNVERIFIED`. DOIs/venues to be
verified online by citation-guard. UNIC base paper authors/venue NOT confirmed —
highest-priority verify.

## Handoff
→ **citation-guard**: zero-orphan check (all 6 keys are cited in text: unic2023,
kendall2017uncertainty, zeng2020gaic, carion2020detr, meng2021conditionaldetr,
radford2021clip), DOI verification of all entries, synthesis scan of Related Work.
