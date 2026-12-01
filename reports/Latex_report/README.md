# Final capstone report (DATS 6501, Fall 2026)

Comprehensive research record of the SAE faithfulness project: every experiment, including unsuccessful, superseded,
inconclusive and provenance-only investigations, with an evidence label for each result. This is a separate deliverable
from the journal manuscript in `research_paper/Latex/`, which keeps only the strongest findings.

* **Output:** `main.pdf` (built locally; see below).
* **Foundation:** the instructor-recommended 39-page manuscript LaTeX at commit `66af595` (not its stale PDF), the
  verified current manuscript at `ff83215`, committed result files and the project documentation.
* **Status:** draft for team review (2026-12-01); individual contribution statements await confirmation by each member.

## Build

```
cd reports/Latex_report
latexmk -pdf main.tex
```

Requires a TeX distribution with `tocloft`, `fancyhdr`, `longtable`, `rotating`, `adjustbox`, `tikz`, `natbib` and
`hyperref` (MiKTeX and TeX Live both work).

## Layout

| Path | Content |
|---|---|
| `main.tex` | Preamble, front matter and section order |
| `sections/` | One file per section; `A_appendix.tex` holds the appendices |
| `tables/ms/` | Tables copied from the journal manuscript (see its README; one caption corrected) |
| `tables/gen/` | Tables generated for this report from committed results |
| `fig/ms/`, `fig/gen/` | Copied and generated vector figures (see `fig/README.md`) |
| `mybib.bib` | Bibliography (44 entries, all verified online) |
| `scripts/` | Generation and verification scripts (below) |
| `verification/` | Claims ledger, check outputs, citation checks and number coverage |

## Scripts (run from the repository root; all read-only outside `reports/Latex_report/`)

| Script | Purpose |
|---|---|
| `scripts/build_report_artifacts.py [--overwrite]` | Generated figures and tables, plus `fig/gen/MANIFEST.csv` with input hashes |
| `scripts/build_architecture_pdf.py [--overwrite]` | Print version of the architecture diagram |
| `scripts/check_report_numbers.py` | Recomputes every ledger row in `verification/claims_ledger.csv`; writes `claims_check.{csv,md}`; exit code 1 on any failure |
| `scripts/number_coverage.py` | Lists prose numbers not in the ledger (`verification/number_coverage.md`) |
| `scripts/verify_citations.py [--overwrite]` | Checks every bibliography entry against arXiv, Crossref or the live URL (`verification/citation_check.{csv,md}`); manual follow-ups in `verification/citation_manual_checks.md` |

## Corrections relative to the journal manuscript

Listed in Appendix I of the report (`sections/A_appendix.tex`, "Verification of This Report") and summarised in
Section 17.10. The journal manuscript was not modified.
