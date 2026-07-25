# Style Humanizer Report — AUFE-Q4 (paper 034)

- Date **2026-07-23** (pass 2) · Worker: gobal-orchestrator / style-humanizer
- Target: `paper/main.tex` (5{,}097 rendered words) · Verdict: **PASS after fixes**
- Supersedes the 2026-07-20 pass. That report claimed 3 remaining em dashes; the
  manuscript was substantially rewritten afterwards (metric-identity correction, new
  Setup paragraph, citation additions) and the count had climbed back to **25**. Style
  budgets do not survive a rewrite — they must be re-measured, which is what this pass did.

## Measurement method

Counts are taken on the **rendered text** (`pdftotext main.pdf`), not the source, so
LaTeX comments, TikZ code and `algorithmic` bodies cannot inflate or hide anything.

| Signal | Before | After | Budget | Verdict |
|---|---|---|---|---|
| Em dashes (narrative) | 25 | **1** (+3 en dashes in compounds/page ranges) | ≤3 | PASS |
| Semicolons | 41 | **17** (3.3 per 1{,}000 words) | ≤2 / 1{,}000 | PARTIAL — see waiver |
| Flagged AI-typical terms (25-term list) | 0 | 0 | 0 | PASS |
| Throat-clearing openers | 0 | 0 | 0 | PASS |
| Runs of 5+ same-length sentences | 0 | 0 | 0 | PASS |
| Sentence length: mean / stdev | 30.0 / 20.8 | 29.6 / 20.5 | high variance wanted | PASS |
| Pagination (`pdf_pagination_check.py`) | — | exit 0, fill 81–93% | no findings | PASS |

**Semicolon waiver.** The 17 survivors are concentrated in the algorithm block
(`\REQUIRE` list), three figure/table captions, and one reference note — contexts where a
semicolon is the conventional separator, not a prose tic. Narrative body text now carries
roughly a third of what it did. Driving the count to 10 would require rewriting captions
into fragments, which reads worse, so the remainder is waived deliberately rather than
left unnoticed.

## What was actually changed (all punctuation-level)

Em dashes were not deleted uniformly — that would produce its own uniform signature.
They were resolved four different ways depending on what the clause was doing: a colon
where the clause enumerates (abstract), parentheses where it is a genuine aside
(Method, Setup, Conclusion), commas where it is appositive (Results), and a full stop
where the clause was really a second sentence (Preliminaries, Discussion).

27 semicolons became sentence boundaries. The one em dash left is inside the
`[design --- needs empirical validation]` provenance tag, which is project notation and
never reads as prose.

## Meaning-preservation invariant (rules §4) — CONFIRMED

Diff-checked after every edit:

- **Numbers** unchanged: 18.91 / 47.85 / 25.79 / 59.60 · 18.34 / 54.15 / 26.65 / 67.34 ·
  19.77 / 51.86 / 27.22 / 65.04 · 21.49 / 56.45 / 29.51 / 71.92 · 20.92 / 50.14 / 28.08 /
  62.46 · 0.0848 / 0.0463 / 0.0755 / 0.0417 / 0.0784 / 0.0434 / 0.0740 / 0.0406 / 0.0765 /
  0.0428 · $-12.7\%$ / $-12.3\%$ · 0.57 points · 23.2 / 59.0 / 32.7 / 72.8.
- **Math** untouched: Eqs. (1)–(7) byte-identical apart from added citations in the
  surrounding prose.
- **Citation keys and their attachment sentences** preserved; new keys were *added*
  (see `citation-guard.md`, same date), none moved or dropped.
- **Claim strength and hedges** unchanged: "we do not treat as a real effect", "we claim
  only that", "suggests", "[design --- needs empirical validation]", "[TODO]" markers all
  intact. No comparison direction was flipped.

## Compile state after the pass

0 errors · 0 undefined references · 0 undefined citations · 0 Overfull hbox · 6 pages.

## AI-use disclosure — still the author's decision

IEEE and most Scopus venues require authors to declare generative-AI assistance in
manuscript preparation. Nothing in this report substitutes for that declaration, and no
claim is made here that the text would pass any external AI detector — that is not
verifiable. The only defensible statement is the one measured above: **the known
heuristic AI signatures (em-dash density, semicolon density, flagged vocabulary,
throat-clearing openers, uniform sentence length) are within or near budget.**

## Handoff

→ recompile done; next natural gate is `ieee-q1-devil-advocate` re-run, since the
manuscript has changed materially since its 2026-07-20 review (which was written before
the ranking-accuracy columns existed).
