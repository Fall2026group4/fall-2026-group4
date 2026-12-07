# Neural Networks readiness: compliance matrix (2026-12-05; branch `paper/neural-networks-submission-prep`)

**Requirements baseline:** the Neural Networks Guide for Authors as supplied by the authors on 2026-12-05
(https://www.sciencedirect.com/journal/neural-networks/publish/guide-for-authors). Automated access to that page returns
HTTP 403, so the page itself was not re-read; the supplied requirements were used. No page limit is stated for Original
full-length Articles, and none is applied.

Manuscript: `research_paper/Latex/main.pdf`, 54 pages (main text pp. 1–27, references pp. 27–29, appendices pp. 30–54),
12 figures, 33 tables, 45 references. Clean build: 0 errors, 0 LaTeX warnings, 0 undefined references or citations, 0
overfull boxes, 4 underfull boxes.

| Requirement | Current state | Status |
|---|---|---|
| Elsevier LaTeX class, complete editable source | `elsarticle` (3p, `nonatbib`); self-contained source ZIP compiles in a clean directory | PASS |
| Concise, informative title | 13 words | PASS |
| Authors, affiliations with country | 4 authors; GWU, Washington, DC, United States | PASS |
| One corresponding author with contact details | Aditi Shukla, email; postal address and phone not yet supplied | PENDING EXTERNAL CONFIRMATION |
| Abstract ≤ 250 words | 238 (source), 243 (PDF text), 246 (hyphenated terms split) | PASS |
| 1–6 keywords | 6 | PASS |
| 3–5 highlights ≤ 85 characters, separate editable file | 5 (75, 82, 68, 77, 77); `highlights.docx` | PASS (author approval pending) |
| Consistent English | British | PASS |
| Section numbering | Sections 1–8 numbered; declarations unnumbered | PASS |
| Editable equations and tables | LaTeX | PASS |
| Every figure and table cited | 12/12 figures, 33/33 tables | PASS |
| Appendix numbering restarts per appendix | Table D.1, E.1, F.1, G.1, H.1, J.1; Fig. E.1, F.1, H.1; equation counter also reset (no appendix equations) | PASS |
| References APA 7 | biblatex-apa (biber); 45 entries verified (see `REFERENCE_VERIFICATION_REPORT.md`) | PASS; 2 entries outstanding (Engels TMLR year; Vig version) |
| DOIs and URLs | DOIs for all DOI-bearing works found; arXiv DataCite DOIs; access dates on web sources | PASS |
| Dataset, model and software citations | OpenWebText, The Pile, GoT, GPT-2, Gemma 2, Gemma Scope, res-jb, SAELens, TransformerLens, PyTorch | PASS |
| Artwork: vector PDF, embedded fonts, no low-resolution rasters | 12 vector PDFs, TrueType fonts, 0 rasters | PASS |
| Artwork as separate files | numbered PDFs in the package | PASS |
| CRediT | 4 authors, recognised roles | PENDING EXTERNAL CONFIRMATION (each author; Professor Jafari's roles provisional) |
| Funding | Elsevier no-grant wording | PENDING EXTERNAL CONFIRMATION (institutional compute: AWS, Kaggle) |
| Competing interests | none declared | PENDING EXTERNAL CONFIRMATION (each author) |
| Elsevier declarations-tool Word document | not generated (must come from the official tool after author confirmation) | ACTION REQUIRED (authors) |
| Generative-AI declaration before references | present; covers code, figures, tables, checks and text; states no generative image tool | PASS (each author confirms) |
| Research data (Option C) | code and results public; checkpoint status and restrictions stated; procedures referenced | PASS; Zenodo v1 published: https://doi.org/10.5281/zenodo.24915440 |
| Originality, exclusive submission | no preprint; course report in the repository | PENDING EXTERNAL CONFIRMATION |
| Article type, section, open-access route | Original full-length Article; Mathematical and Computational Analysis; subscription | PENDING EXTERNAL CONFIRMATION |
| biblatex/biber accepted by Editorial Manager's LaTeX build | not verified; `main.bbl` is included in the package | NOT VERIFIED (fallback: `elsarticle-harv`) |

## Remaining blockers before submission
1. Approval of the manuscript, author order, CRediT roles and declarations by all four authors (`AUTHOR_CHECKLIST.md`).
2. Elsevier declarations-tool document, generated through the official tool.
3. Corresponding author's postal address and telephone.
4. Zenodo publication of the 512 cleared checkpoints, then the post-publication data statement with the verified DOI
   (optional before submission; the current statement is accurate).
5. Two reference decisions (Engels TMLR year; Vig version).
6. Confirmation that Editorial Manager builds biblatex/biber sources, or switch back to `elsarticle-harv`.
