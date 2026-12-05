# Numerical and scientific verification of the revised manuscript (2026-12-01)

Scope: the journal manuscript `research_paper/Latex/` after the revision for Professor Jafari's review. No experiment was
rerun. Run the checker from the repository root:
`python research_paper/verification/check_manuscript_numbers.py` → `claims_check.{csv,md}`.

## 1. Claims ledger

`claims_ledger.csv`: **83 rows, 83 PASS** (76 recomputed from committed result files at the printed precision, 7 traced
to a committed document or script). Each row checks that the snippet still occurs in the manuscript file, so later
edits that change a number make the row fail.

Coverage: every number in the abstract; all new or corrected numbers of this revision; the headline numbers of Findings
1–4; the statistical-resolution numbers; three cells of the new Table 2. **Not covered:** most numbers inside the
generated appendix tables (they are written by `scripts/shared/build_paper_artifacts.py` from the result files and were
not re-derived here), the unchanged prose numbers of the appendices, and sample sizes and constants. The report branch's
334-row ledger (`origin/report/final-capstone-report:reports/Latex_report/verification/claims_ledger.csv`) covers many
of the same values in the report's wording; it was used as a map to sources, not as evidence. Not every number in the
manuscript has been independently re-verified.

Manual checks (not in the ledger): "about 1,000 times more unique tokens" = 99,999,744 / 101,600 = 984; "about 26 times
more token presentations" = 99,999,744 / 3,840,000 = 26.0; "about 38 passes" = 3,840,000 / 101,600 = 37.8.

## 2. Corrections made in this revision

| # | Original claim | Corrected claim | Primary source | Method | Location | Uncertainty |
|---|---|---|---|---|---|---|
| 1 | Smallest attainable bootstrap p "about 0.002" | 0.001 | `scripts/cross_model/03_matched_splicing_analysis.py:27,140` (`NB = 1000`; `p = min(1, 2*min(tail) + 1/NB)`) | read code; frozen `h1_by_sae.csv` min p_boot = 0.001 | §4.5; App. B | none |
| 2 | Holm labels of "both analyses" carry no weight, yet "64/64 after Holm" | Floor applies to the 159-cell GPT-2 families (min adjusted p 0.159); Gemma 26/6-cell families attainable (0.026/0.006), so 64/64 stands | `analysis_v1/h1_by_sae.csv` p_holm by family | recomputed | §4.5; §5.1; App. B, H; Table J.32 | none |
| 3 | R4 "16–17 %" (suggested 17.7 %) | 17.4 % (L8) and 16.3 % (L11) vs MSE control; 17.0 % / 16.1 % vs scaled base | `results/shared/m5_confirmatory_test/comparisons.csv` K1, K4 | full precision: (0.062290 − 0.051443)/0.062290 = 17.41 %; per-seed mean 17.41 %; 17.7 % = (0.062 − 0.051)/0.062 from rounded values; §5.4 now prints 0.0623 → 0.0514 (see `research_paper/submission/R4_RESOLUTION.md`) | §5.4; Table 2 | NUMERICALLY RESOLVED — instructor confirmation pending |
| 4 | Table D.5 caption L1 "0.94–0.97" | 0.93–0.97 | `results/repe/sae_patch_decomposition/architecture_summary.csv` (TopK 0.931) | recomputed | Table D.5; generator string | none |
| 5 | 31–74 % / 35–79 % "across layers and comparisons" | the three old-to-scaled comparisons C1–C3 | M5 `comparisons.csv` | C1–C3 NMSE 30.8–73.7 %, ΔCE 35.5–78.8 %; A1 (equal width) 22.0–35.0 % / 33.6–40.3 % | Abstract; §5.4 | none |
| 6 | Pooled 0.89 → within-layer 0.05 example (historical, length-confounded RepE) | GoT task error vs frozen truth gap: pooled ρ 0.56 (72 SAEs, layers 4–11), within-layer mean 0.27 (−0.23 to 0.82) | `results/shared/m0_within_layer_reanalysis/pooled_vs_within_corrections.csv` | recomputed | §5.1 | none |
| 7 | Error-term truth AUROC 0.62–0.68 | 0.61–0.68 | M2 `summary_by_layer_arch.csv` (TopK 0.6148) | recomputed | §5.2 | none |
| 8 | S5 own-error frozen gap 0.26–0.32; covariance-matched 0.21–0.26 | 0.26–0.31; 0.20–0.26 (isotropic 0.23–0.30, shuffled 0.15–0.20 added) | `results/shared/audit_sensitivity/s5_noise_references/by_layer.csv` (layers 6–11, base) | recomputed (0.2565–0.3149; 0.2048–0.2611) | §5.2; App. C | the S5 README keeps the older ranges |
| 9 | R2 "cosine learning-rate decay" | 500-step linear warm-up; linear decay over the last 20 % | `scripts/openwebtext/17_streaming_sae_training.py:51,163–168`; R2 README line 31 | read code | §4.3; App. A | none |
| 10 | S5 "92 of 99 cells" (implied base layers 3–11) | base SAEs layers 3–11 plus scaled SAEs at layers 8 and 11 | S5 `by_layer.csv` | recomputed | App. C | none |
| 11 | Rank-4 subspace ">90 % at the same late site"; "property of the SAE basis, not of the task" | holds at layer 8 (0.913); at layer 11 rank-4 carries 0.619, no more than the SAE | `results/repe/r5_causal_subspace_skyline/summary.csv` | recomputed | §5.3; §6 | none |
| 12 | Gemma "every SAE"/"both models" at 128 tokens | 49/52 Gemma cells; Pile layers 0–2 not supported (L1 ratio 0.742, d = −0.0072, CI [−0.0139, −0.0007]) | `a4_ctx128/analysis_a4/{h1,summary}_by_sae.csv` | recomputed | Abstract; §5.1 | none |
| 13 | `paulo2024automatic` without pages | PMLR 267:48393–48421 | report `citation_manual_checks.md` (PMLR index) | traced, not re-fetched | references | not independently re-checked here |

Also verified unchanged: frozen logistic 0.28–0.29, mass-mean 0.02–0.03, re-fitted 0.07–0.12, noise 0.25–0.26 (M2); M4
93–97 % / 62–68 % and T_full 0.022–0.044 nats; M0 β 0.165 (Holm p 0.0008), Holm p 0.044, 99.8 % (README), p = 0.89
(README); M6 ΔCE and random ΔCE; R3 36/36, ratios 1.39–6.16, L0 12.5–461.5; XB Gemma 52 + 12 Holm-supported; A4
297/318 and 49/52.

## 3. Post hoc sensitivity analysis (new)

`results/cross_model/posthoc_xb_highres_bootstrap/` (exploratory, not pre-registered): 200,000 document-bootstrap
resamples, seed 20261201, same statistic, pairing and Holm families; gate reproduced all 752 frozen p-values and
intervals. No uncorrected verdict changed; at 128 tokens Holm supports 287/318 GPT-2 cells; Gemma unchanged. No
pre-registered classification was changed.

## 4. Scientific checks

| Check | Result |
|---|---|
| Reconstruction treated as proof of information or causal preservation | No; abstract and §8 say "not sufficient"; necessity "not tested" |
| Non-significance treated as equivalence | No; PCA equivalence margin met in 0/40 cells stated; truth "no detectable gain" with MDE |
| Confounded causal effect attributed to depth | No; depth × token position confound stated in abstract, §1, §5.3, §7, §8, Table 2 |
| Scaling gains attributed to width | No; data ×984, width ×4 and recipe stated; equal-width ablation reported |
| Validation presented as held-out confirmation | No; §4.6 lists the held-out evaluations; Table 2 gives evidence levels |
| Steering success as SAE-specific mediation | No; SIL inconclusive; patches "carry", not "mediate" |
| Unperformed experiments presented as done | No; behavioural covariance/shuffle controls, variance-matched enrichment, re-fit under noise, depth × position design listed as not run |
| Public checkpoint availability claimed | No; "not currently held in a public archive" |
| Cross-model generalisation overstated | No; Gemma qualified by context, population and arm; depth matching descriptive; no ranking |

## 5. Bibliography

44 entries, 43 cited (`neuronpedia` uncited, as before), 0 undefined citations. The bibliography is identical to the
report's `mybib.bib`, whose 44 entries were checked online on 2026-12-01 (32 automatically against arXiv/Crossref, the
rest by hand; `origin/report/final-capstone-report:reports/Latex_report/verification/citation_{check,manual_checks}.md`),
except for the PMLR pages added here from that check. No entry was re-fetched in this session. BibTeX warns of empty
pages for 4 entries without page numbers (arXiv-style or proceedings entries).

## 6. LaTeX build (latexmk, MiKTeX; clean build 2026-12-01)

**Build of 2026-12-04 (availability statement revised):** 53 pages (text to p. 27, references pp. 27–29, appendices
pp. 30–53), 0 errors, 0 LaTeX warnings, 0 overfull, 4 underfull, 0 undefined references or citations; claims ledger
83/83.

**Closeout build (2026-12-01, after the R4, proofreading and float changes):** 54 pages (text to p. 26, references
pp. 27–29, appendices pp. 30–54), 12 figures, 33 tables, 0 errors, 0 LaTeX warnings, 0 overfull, 4 underfull, 0
undefined references or citations. Pages 18 and 21 no longer hold a lone figure; Table J.32 moved to the end of
Appendix H; the last page is the end of the evidence longtable. Pages inspected in the closeout: 18–22, 40, 52–54.

First revision build (superseded):

53 pages (main article pp. 1–29: text to p. 27, references pp. 27–29; appendices pp. 30–53), 12 figures, 33 tables
(3 in the main text), 0 errors, 0 LaTeX warnings, 0 undefined references, 0 undefined citations, 0 overfull boxes,
4 underfull boxes (one bibliography paragraph and three cells of a narrow appendix table), 4 hyperref "Token not allowed
in a PDF string" warnings caused by `\corref` in the author list (bookmark text only), 0 missing figures. Before the
revision: 49 pages, main article 26. Visual inspection covered 11 of 53 pages (1, 2, 12, 13, 17, 20, 24, 27, 32, 50, 53)
at 60 dpi; the others were not inspected.
