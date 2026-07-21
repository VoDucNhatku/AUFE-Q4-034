# LaTeX-fix + Compile Report — AUFE-Q4 (paper 034)

- Date 2026-07-20 · Worker: gobal-orchestrator / latex-fix · Engine: MiKTeX pdflatex

## Compile chain
`pdflatex → bibtex → pdflatex → pdflatex` — all four passes exit 0.
Output: `paper/main.pdf`, **4 pages**, 257 KB.

## Log audit
| Check | Result |
|---|---|
| Undefined citations | 0 |
| Undefined references (\ref/\eqref) | 0 |
| BibTeX warnings/errors | 0 (all 6 entries resolved) |
| Overfull \hbox | 0 |
| Multiply-defined labels | 0 |
| Font warning | 1 cosmetic (`OT1/ptm/m/scit` Times italic-smallcaps auto-substituted) — harmless |

## Math rendering
All display equations compiled: `eq:lextra`, `eq:lau`, `eq:residual`, `eq:gate`,
`eq:lrank`, `eq:total`, plus the inline stationary-point derivation
$s_i^\star=\log r_i$. Cross-references via `\eqref` all resolved (0 undefined).
Provenance tags [cited]/[design]/[derived] preserved in text.

## Note on KaTeX/MathJax (latex-katex-compat)
That rule governs the Markdown NOTES (dual-engine preview). This deliverable is a
compiled LaTeX submission, so the binding check is "does pdflatex build it" — it does.
No `\tag`/`\label` KaTeX pitfalls apply to the submission PDF.

## Handoff
→ **ieee-q1-devil-advocate**: adversarial review of the compiled manuscript against
claims-ledger C-005 (must not claim above tier T1 / Scopus-Q4).
