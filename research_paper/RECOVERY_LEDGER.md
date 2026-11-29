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
* The research highlights (a separate file, not in the PDF). A new draft is in `HIGHLIGHTS_DRAFT.md`, awaiting author approval.
* Exact page breaks and float placement may differ slightly.

## Progress
| Milestone | Status |
|---|---|
| M1: reference PDF, checksums, 13 vector figures, ledger | done |
| M2: template, front matter, §1–§4, bibliography | done: pages 1–9 word-for-word identical to the recovered PDF (differences only in apostrophe/math glyph encoding); page starts match on 8 of 10 pages, the other two by one word and one line |
| M3: §5 results (Findings 1–4), Tables 2–7, Figs. 3–8 | done: word diff of pages 10–25 shows only appendix letters and table numbers (pending M5), apostrophe encoding and float positions |
| M4: §6–§8, declarations, references | done: declarations keep the red author placeholders; rendered reference list matches the printed one word for word |
| M5: appendices A–J (Tables D.8–J.32, Figs. E.9–H.12) | done: whole document has 26,318 words in both PDFs and the same word multiset (differences only in math-glyph encoding); 44 pages instead of 45 (Latin Modern vs bitmap EC fonts; float placement) |
| M6: verification against the recovered PDF, clean build, tests, source ZIP | done (2026-11-28): see Final verification |

## Final verification (M6)
| Check | Result |
|---|---|
| Wording | 26,318 words in both PDFs, identical as a multiset; remaining diffs are math-glyph encoding, apostrophe glyphs and float placement |
| Equations (1)–(12) | identical wording and numbering; page 7 visually identical |
| Figures | 13 files = the exact vector objects of the recovered PDF; captions match word for word |
| Tables 1–7, D.8–J.32 | rendered text matches; captions and numbering match |
| Citations and references | 43 printed references match word for word |
| Clean build | `git archive` of the branch into an empty directory, `latexmk -pdf`: exit 0, 44 pages, 0 undefined references or citations, 0 missing files, 0 overfull boxes; only the 4 known `hyperref` `\corref` warnings |
| Tests | `python -m pytest -q src/tests`: 296 passed, 2 skipped |
| Pages | 44 instead of 45 (fonts; see Build environment) |
| `Latex/main.pdf` | replaced by the rebuilt 44-page PDF; the 39-page PDF stays in Git history |

## Bibliography
43 references printed in the recovered PDF: 29 match existing `references.bib` keys (kept; author fields kept from the
committed file), 14 are new and were verified against their sources on 2026-11-28 (arXiv API for 10; Crossref for
Olshausen & Field 1996 and Olah et al. 2020; the article pages for the two Transformer Circuits works). The uncited
`neuronpedia` entry is kept.

## Build environment
TinyTeX (TeX Live 2026, pdfTeX 1.40.29) in the user's home directory; `elsarticle` 3.5. The recovered PDF was built
with pdfTeX 1.40.28 using T1-encoded bitmap (Type 3) EC fonts, i.e. without Latin Modern; the reconstruction uses T1 with
Latin Modern vector fonts. Wording is unaffected; line breaks can shift by a word or a line.

## Numerical cross-check (M3–M4)
Numbers in §5–§8 that were already in the 39-page source come from the committed generated tables. The 31 numbers that
were new in the 45-page text were each traced to a committed result README: cross-model splicing (`cross_model/
xb_matched_splicing/`, incl. `a4_ctx128/`), XTG (`cross_model/xtg_truth_preservation/`), SIL
(`repe/sae_in_the_loop_mediation/`), E1 (`shared/e1_task_l0_matched_topk/`), the Gemma width×L0 study
(`gemma2_pile/r3_gemma_scope_ladder/`), XF (`cross_model/xf_fresh_cities_test/`) and the truth-subspace replication
(`geometry_of_truth/truth_subspace_preservation/replication/`). No discrepancy found. Rounding noted, not changed:
res-jb layer-8 L0 is 67 on OWT-XM and 68 on the Pile; the text reports 67.

## Discrepancies and open items
* **Fixed 2026-11-28 (user-approved formatting corrections; wording unchanged):**
  * "Appendix Appendix X" (11 places; `elsarticle` already prints "Appendix" in `\ref`) now reads "Appendix X".
  * Bibliography case protection: SAELens, TransformerLens, Gemma Scope … Gemma 2, JumpReLU, AI, ACL had been
    lower-cased by BibTeX (e.g. "Saelens", "aCL Anthology"); braces added in `references.bib`.
* Open (for the restructured manuscript): the text uses both "re-trained" (abstract, introduction, Fig. 5 and E.9
  legends, generated appendix tables) and "re-fitted" (results) for the same reader.

* **Missing provenance, resolved 2026-11-28:** Appendix J names `build_final_paper_figures.py`, which was lost. It has
  been recreated (`scripts/shared/build_final_paper_figures.py`, user-approved) and rebuilds all 13 figures from
  committed results into `research_paper/figures_regenerated/` (see its README: 7 pixel-identical, Figs. 1, 2, 6, 8
  re-implemented with the same data). The manuscript keeps the recovered originals; the Appendix J sentence is now
  accurate and was not changed.
* The 39-page section files (`03_reconstruction.tex` … `12_appendix.tex`) and `tables/t_evidence.tex` are no longer
  compiled but are kept: deleting needs author approval, and `09_discussion.tex` and `t_evidence.tex` are the files
  PR #61 edits. The recovered Table J.32 is in the new file `tables/t_evidence_j32.tex`.
* Four `hyperref` "Token not allowed in a PDF string" warnings come from `elsarticle`'s `\corref` in the PDF author
  field; the recovered PDF's author field shows the same artefact.

## Relationship with PR #61 (Dhruv Rai)
PR #61 (`dhruv-paper-sil-pcacm` → `main`, open) edits the 39-page files `sections/09_discussion.tex` and
`tables/t_evidence.tex` (plus a changelog entry). All three of its updates are already in the recovered 45-page text:
E1 "only 1 of the 4 … persists after BH" (Table 2, §5.2), SIL random-decoder control also "mediated", specificity
inconclusive (Table 2, §5.3, §7), PCA-CM test "0 of 20 cells" (Table 2, §5.2). The recovery therefore does not need #61's
text and does not touch its branch. Coordination needed before either merges: the recovery stops using
`09_discussion.tex` (the 45-page Discussion is `06_discussion.tex`), and `t_evidence.tex` was checked against the
recovered Table J.32 in M5: J.32 contains #61's three row updates (E1 validation with caveat, SIL validation;
inconclusive, PCA-CM-T test) plus eight further final-phase rows; it lives in a separate file so #61 is not overwritten.

## Status at stop (2026-11-28)
Restructuring in progress; see `docs/RESEARCH_PROGRESS.md` §68 for what is unfinished and the exact next steps.

## Journal restructuring (2026-11-29)
The manuscript is no longer a word-for-word copy of the recovered PDF: Tables 3, 4, 6 and 7 moved to the appendices,
Section 5 was condensed with the full original text moved to the appendices, "re-trained" became "re-fitted" for the
reader, and figures come from `Latex_Fig_journal/`. The commit `017763f` remains the verified recovered state. Every
number in the f9fd2bc source is still present; see `docs/RESEARCH_PROGRESS.md` §69.

## Publication cleanup (2026-11-29)
Layout-only follow-up to `189e981`: Figs. 2, 3, 5 and 7 redrawn for print from the same data, title spelling
"Behavioural", table and bibliography formatting, appendix float placement. No number changed; see
`docs/RESEARCH_PROGRESS.md` §70.
