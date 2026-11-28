# Manuscript reconstruction ledger

Branch `paper/manuscript-recovery`, started 2026-11-28 from `main` `df9978c`.

**Target:** the 45-page manuscript compiled on 2026-11-28 at 09:15 UTC (pdfTeX 1.40.28), recovered from the claude.ai
artifact "SAE Faithfulness Manuscript". Its LaTeX source was never committed and is lost. The original PDF is kept
unchanged in `recovery_reference/manuscript_artifact/SAE_faithfulness_manuscript.pdf`
(SHA-256 `1202b4ceec1ca98aa4dd4d4e7b753a7d26b031207b25eb7a6efa54118f0a017a`; `recovery_reference/SHA256SUMS` is the
unchanged checksum list of the full recovery ZIP).

**Method:** text is transcribed from the recovered PDF (PyMuPDF extraction, checked against the page images);
LaTeX from the 39-page `main` version is reused only where the wording is identical. Nothing is paraphrased or added.

## Verified template configuration
| Property | Measured in the recovered PDF | Setting |
|---|---|---|
| Paper | A4, 595 × 842 pt | `elsarticle` (1p/3p/5p are A4) |
| Text block | 465.8 pt wide, one column | `3p` (`\textwidth` 468 pt; 1p 384 pt, 5p 522 pt two-column) |
| Body font | 9.96 pt Computer Modern | default 10pt |
| References | "Alain, G., Bengio, Y., 2016. Title. arXiv preprint …" | `elsarticle-harv` (author–year) |
| PDF author field | "Aditi Shukla; Dhruv Rai; Simbarashe Simbanegavi; " | written by `elsarticle` |

## Figures (all recovered as the exact vector files the 45-page build included)
The build stored each figure's original path (`/PTEX.FileName`). Each was extracted from its PDF form object, unchanged.

| Fig. | File | Status on `main` before recovery |
|---|---|---|
| 1 | `Latex_Fig/fig_framework.pdf` | new |
| 2 | `Latex_Fig/fig_methods.pdf` | new |
| 3 | `Latex_Fig/fig_reconstruction_behaviour.pdf` | existed; replaced (regenerated version) |
| 4 | `results/gemma2_pile/gemma_scope_splicing/figures_vector/fig3_h_g1_paired_difference.pdf` | new |
| 5 | `Latex_Fig/fig_m2_information.pdf` | existed; replaced |
| 6 | `Latex_Fig/fig_crossmodel.pdf` | new |
| 7 | `Latex_Fig/fig_m3_sites.pdf`, `Latex_Fig/fig_m4_preservation.pdf` | existed; replaced |
| 8 | `Latex_Fig/fig_scaling.pdf` | new |
| E.9 | `Latex_Fig/fig_rlm_layers.pdf` | existed; replaced |
| F.10 | `Latex_Fig/fig_impl_multilayer.pdf` | existed; replaced |
| F.11 | `Latex_Fig/fig_e3_preservation.pdf` | existed; replaced |
| H.12 | `results/gemma2_pile/gemma_scope_splicing/figures_vector/fig2_splicing_by_layer.pdf` | new |

## Not recoverable exactly
* The LaTeX markup itself (macros, labels, comments); only the rendered output survives.
* The figure-generating code for the new and regenerated figures (the updated `build_paper_artifacts.py` was not
  committed). The figure files themselves are exact.
* The `.svg` copies in `Latex_Fig/` still show the older figure versions.
* The research highlights (a separate file, not in the PDF); a new draft is needed for author approval.
* Exact page breaks and float placement may differ slightly.

## Progress
| Milestone | Status |
|---|---|
| M1: reference PDF, checksums, 13 vector figures, ledger | done |
| M2: template, front matter, §1–§4 | pending |
| M3: §5 results (Findings 1–4) | pending |
| M4: §6–§8, declarations, references | pending |
| M5: appendices A–H | pending |
| M6: verification against the recovered PDF, clean build, tests, source ZIP | pending |

## Discrepancies and open items
(none yet)

## Relationship with PR #61 (Dhruv Rai)
To be checked: whether the 45-page text already contains #61's three updates (E1 validation outcome, SIL inconclusive
specificity, PCA-CM-T P1 confirmed).
