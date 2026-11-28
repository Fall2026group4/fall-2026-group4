# Instructor Review #10: repository-wide requirements audit (2026-11-28)

Evidence was taken from `origin/main` at `df9978c` and from the remote at the time of writing. Per the review's rule,
an item counts as fixed only once it is merged to `main`.

**Source of the requirements.** The full Review #10 text is a project-board ticket. The GitHub token on this machine
lacks the `read:project` scope, so the ticket body could not be read (`gh auth refresh -s read:project` would grant it).
The items below come from issue #44 (the team's replies list them), issues #58–#60 and the author's request.

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | Delete stale and merged branches | **Partially completed** | 16 remote branches remain: `main`, `aditi`, `sae-research`, `paper/manuscript-recovery` (active), `dhruv-paper-sil-pcacm` (open PR #61) and 11 `simba-*` branches. Aditi's 29 other branches were deleted on 2026-11-26. Dhruv archived `dhruv` and `dhruv-causal` as tags (#44 comment). Of the 11 `simba-*` branches, 5 have no commit outside `main` (`simba-final-presentation`, `-gemma-m6-results`, `-gemma-pile`, `-gemma-pile-2b-test`, `-gemma-pile-eda`) and can be deleted safely; 6 still hold unmerged commits (`simba-geometry-truth-eda` 6, `simba-got` 9, `simba-got-stages-gemma-eda` 8, `simba-cleanup-scripts-results` 1, `simba-gemma-pile-2a-test` 1, `simba-method-a-multilayer` 1) and need Simba's decision (archive tag or merge). `sae-research` has no commit outside `main`, but it is the working branch named in `CLAUDE.md` and is kept on instruction. `aditi` holds 1 unmerged commit (below). |
| 2 | Resolve open PRs | **Partially completed** | 1 open PR: #61 (Dhruv; paper evidence table and Discussion). Its three updates are already in the recovered manuscript; it edits only the old 39-page files (`research_paper/RECOVERY_LEDGER.md`). PRs #37–#53 were integrated through #54 and merged on 2026-11-28; #55–#57 are merged. |
| 3 | Replace PNG figures with vector formats | **Partially completed** | Every manuscript figure is a vector PDF (`research_paper/Latex_Fig/`, Gemma `figures_vector/`) and can be rebuilt by `scripts/shared/build_final_paper_figures.py` (on `paper/manuscript-recovery`). On `main`, 68 PNGs remain and 67 have no PDF/SVG twin: `results/**/figures` (46), `presentation/assets` (10), `docs/eda_figures` (3, moved per F7; no source data to regenerate them), `results/openwebtext/convergence` (5), others. None of these are in the paper. |
| 4 | Remove unnecessary notebooks | **Partially completed** | Three obsolete notebooks were removed in #57. One remains: `notebooks/r3_kaggle_runner.ipynb` (Dhruv's R3 runner; R3 results are in the paper, so it is provenance). Keep it or convert it to a script: Dhruv to decide. |
| 5 | Root-directory organisation | **Partially completed** | Root on `main`: `.github`, `CLAUDE.md`, `LICENSE`, `README.md`, `architecture`, `aws`, `configs`, `cookbooks`, `data`, `demo`, `docs`, `notebooks`, `notes`, `presentation`, `proposal.md`, `reports`, `requirements.txt`, `research_paper`, `results`, `scripts`, `src`. The README was rewritten (2026-11-28). Still loose: `notes/` (one onboarding note), `aws/` (one README), `cookbooks/` (README only after #57), `demo/` (README only), and `CLAUDE.md`, which an earlier cleanup request asked to remove from the root. Moving or removing them needs the team's approval. |
| 6 | Individual explanations (in own words) | **Partially completed** | Dhruv: `reports/Progress_Report/2026-11-14_dhruv_retrospective.md`, "In my own words" (`268fae3`, on `main`). Simbarashe: `reports/Progress_Report/2026-11-16_simbarashe_individual_contribution.md` (on `main`). Aditi: `my_explanation.pdf` (`54fdbbb`) is only on branch `aditi`, **not on `main`**; it needs a PR. |
| 7 | Progress reports | **Partially completed** | `reports/Progress_Report/` holds 2026-09-29, 2026-11-13 (GPT-2 retrospective), 2026-11-14 (Dhruv) and 2026-11-16 (Simbarashe); its `README.md` is a heading only. The weekly journal is `docs/RESEARCH_PROGRESS.md` (§1–§67). No progress report after 2026-11-16 is filed in `reports/`. |
| 8 | Five-page project report | **Pending** | `reports/Latex_report/main.tex` (1,727 words) still has the November title "SAE-Faithful: Are Sparse Autoencoder Features Causally Faithful to Their Auto-Generated Labels?", which is not the project's final question. It lists the third author as "Simbanegavi Simbarashe" (the manuscript has "Simbarashe Simbanegavi"). Its 5-page PDF (2026-11-13) is not committed. It must be rewritten from the final manuscript, or retired as Simbarashe proposed in #44. |
| 9 | Manuscript in the Neural Networks / `elsarticle` template, ~25 pages, four findings | **In progress** | Recovered 45-page manuscript verified (`paper/manuscript-recovery`). Restructuring per the approved plan follows in the same branch. Not yet on `main`. |
| 10 | Final presentation, poster, videos (issue #60) | **Pending** (outside this audit's evidence) | No poster or video files on `main`; `presentation/` holds `gpt2_results_slides.md` and PNG assets. Rehearsal planned for 2026-12-01 (issue #60). |

## Actions that need a team member (not done here)
* Simba: decide on the 6 `simba-*` branches with unmerged commits; delete the 5 fully merged ones.
* Dhruv: close or rebase PR #61 after the manuscript is merged (its content is already in the recovered text); decide
  on `notebooks/r3_kaggle_runner.ipynb`.
* Aditi: open a PR for `my_explanation.pdf`; approve deleting `CLAUDE.md` from the root and the loose folders.
* Team: rewrite or retire the five-page report; decide what to do with the 67 PNGs (re-export as SVG where the data
  exist, or move to an archive folder outside `results/`).
