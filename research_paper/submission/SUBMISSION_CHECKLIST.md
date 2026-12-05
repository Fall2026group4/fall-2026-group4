# Submission checklist (DRAFT — NOT APPROVED FOR SUBMISSION; 2026-12-05)

Tick on the day of submission. Mandatory items first.

## Before uploading (mandatory)
- [ ] All four authors approve the manuscript, author order, affiliations and their own CRediT roles (`../AUTHOR_CHECKLIST.md`)
- [ ] Each author confirms competing interests, funding (including any institutional compute) and the AI declaration
- [ ] Elsevier declarations-tool Word document generated through the official tool
- [ ] Corresponding author's postal address and telephone added to Editorial Manager (and to the title page if required)
- [ ] Exclusivity and originality statements confirmed; cover letter brackets resolved
- [ ] Section (Mathematical and Computational Analysis) and subscription route confirmed
- [ ] Engels (TMLR year) and Vig (version) reference decisions taken
- [ ] Rebuild: `cd research_paper/Latex && latexmk -pdf main.tex` → 0 errors, 0 undefined; `python research_paper/verification/check_manuscript_numbers.py` → all PASS
- [ ] Source ZIP rebuilt and compiled in a clean directory

## Files to upload
- [ ] Manuscript PDF (`manuscript/manuscript.pdf`)
- [ ] LaTeX source ZIP (`latex_source/NN_manuscript_source.zip`, includes `main.bbl`)
- [ ] Figures 1–8, E.1, F.1, F.2, H.1 as separate PDFs (`figures/`)
- [ ] Highlights (`highlights/highlights.docx`)
- [ ] Cover letter (from `cover_letter/COVER_LETTER_DRAFT.md`, finalised)
- [ ] Declarations-tool document
- [ ] Data statement text (`data_and_code/DATA_AND_CODE_AVAILABILITY.md`)

## Optional or later
- [ ] Graphical abstract (not prepared; optional)
- [ ] Zenodo DOI for the 512 OpenWebText-only checkpoints, inserted only after publication and download verification
- [ ] Suggested reviewers, if requested

## Not part of the journal submission
Capstone final report, presentation video, website, checkpoint binaries, raw datasets, activation caches, credentials.
