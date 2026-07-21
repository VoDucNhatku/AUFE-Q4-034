# Style Humanizer Report — AUFE-Q4 (paper 034)

- Date 2026-07-20 · Worker: gobal-orchestrator / style-humanizer
- Target: `paper/main.tex` · Pass: **PASS** (after fixes)

### Issues fixed
| # | Category | Location | Fix | Auto |
|---|----------|----------|-----|------|
| 1 | Flagged term | Intro (identity-init) | "Crucially" → "Importantly" | Yes |
| 2 | Flagged term | Method (gate) | "Critically" → "Notably" | Yes |
| 3 | Em dash | Intro | "scoring --- precisely" → "scoring, which are precisely" | Yes |
| 4 | Em dash | Related (uncertainty) | "for --- ... ---" → "for (...)," | Yes |
| 5 | Em dash | Method (prelim) | "decoder --- the limitation" → "decoder, the limitation" | Yes |

### Em dash budget
Prose narrative em dashes reduced from ~8 to 3 (lines 53–54 achievement pair, 361
discussion). Remaining `---` are inside a `[design ...]` provenance tag, a `\TODO{}`
marker, or invisible LaTeX section comments (`% --- ---`), none of which reach the reader.

### Burstiness
Discussion and Introduction retain long/short variation (highest burstiness sections);
Methods stays procedural. No run of 5+ equal-length sentences flagged.

### Meaning-preservation invariant §4 — CONFIRMED unchanged
- All result numbers intact: 0.1834 / 0.1891 / 0.0740 / 0.0406 / 0.0848 / 0.0463 /
  0.2149 / 0.2092 and $-12.7\%$ / $-12.3\%$ (grep-verified after edits).
- No math, citation key, claim-strength word (consistently / only / does not improve),
  hedge, or comparison direction was altered. Edits were punctuation/word-choice only.

### Acceptance
- [x] Flagged terms replaced · [x] Em dashes within budget · [x] No throat-clearing
- [x] Paragraph length varied · [x] Binary contrast ≤2 · [x] Invariants diff-checked

### AI-use disclosure (author decision)
IEEE and most Scopus venues require authors to disclose generative-AI assistance in
manuscript preparation. This is the **author's** call — surface once, do not decide
silently. Add the venue's required disclosure statement before submission.

### Handoff
→ **latex-fix + compile**: verify math renders and document compiles; then
ieee-q1-devil-advocate.
