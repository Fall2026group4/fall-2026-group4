# Author approvals and submission requirements

**Team confirmations recorded 2026-12-05:** all authors used ChatGPT (OpenAI) and Claude (Anthropic) — the generative-AI
declaration now covers both; Professor Amir Hossein Jafari has agreed to his authorship (order and CRediT roles
unchanged); no author has competing interests (standard declaration kept); Aditi Shukla is the corresponding author;
funding statement kept; section Mathematical and Computational Analysis; submission planned for 2026-12-07. Remaining:
the authors agree the final manuscript version before submission; Zenodo DOI (external). The tables below are kept as
the earlier record.

**CRediT update (2026-12-05):** Conceptualization added to Aditi Shukla, Dhruv Rai and Simbarashe Simbanegavi on the documented evidence in `submission/CONCEPTUALIZATION_RECOMMENDATION.md`; subject to final team agreement.

Status on 2026-12-05 (branch `paper/neural-networks-submission-prep`, journal-compliance revision; not committed). The
manuscript has no red `\authortodo` placeholders. Everything below needs an author's confirmation before journal submission.
**Submission requires the approval of all four authors.** The instructor-review version remains at commit `90598de`.

## Approval of the revised manuscript

| Author | Approves manuscript | Approves own CRediT roles | Competing interests | Funding | AI declaration matches own use | ORCID (optional) |
|---|---|---|---|---|---|---|
| Aditi Shukla | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ |
| Amir Hossein Jafari | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ (not supplied) |
| Dhruv Rai | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ |
| Simbarashe Simbanegavi | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ |

## Items filled in the manuscript, subject to approval

| # | Item | Where | Current text | Still needed | Who |
|---|---|---|---|---|---|
| 1 | Author order | `main.tex` | Shukla, Jafari, Rai, Simbanegavi (provisional) | all four approve | all |
| 2 | Corresponding author | `main.tex` | Simbarashe Simbanegavi, s.simbanegavi@gwu.edu | agreed; supply postal address and telephone for Editorial Manager | Simbarashe |
| 3 | E-mails | `main.tex` | as650@gwu.edu; ajafari@gwu.edu; dhruv.rai@gwmail.gwu.edu; s.simbanegavi@gwu.edu | Dhruv: personal or institutional address | Dhruv |
| 4 | Affiliations | `main.tex` | students: The George Washington University, Washington, DC, United States; Professor Jafari: Data Science Program, Columbian College of Arts and Sciences, The George Washington University, Washington, DC 20052, United States (from the official GW faculty page, read 2026-12-01) | confirm; students may add a department | all |
| 5 | CRediT | `sections/09_declarations.tex` | Students' roles unchanged; Professor Jafari: Methodology, Validation, Supervision, Writing – review & editing | each author approves; decide on Conceptualization for Professor Jafari (not substantiated by the record; see `submission/JAFARI_CONTRIBUTION_AUDIT.md`) | each author |
| 6 | Competing interests | declarations | "no known competing financial interests or personal relationships" | each author, including Professor Jafari, confirms | each |
| 7 | Funding | declarations | Elsevier no-grant wording | confirm; **flag:** was AWS EC2 or Kaggle compute provided through the university or a programme that must be declared? | all |
| 8 | Acknowledgements | declarations | removed: the only acknowledgement thanked the course instructor, now a co-author | add others (e.g. compute providers) if wanted | all |
| 9 | Generative-AI declaration | declarations | 2026-12-05: adds "All figures were drawn by plotting code from committed result files; no generative AI tool was used to create or alter images or experimental data." | each author confirms it matches their own use | each |
| 10 | Data and code availability | declarations | 897 recovered and verified; 512 prepared for Zenodo, publication pending; 385 withheld (357 GoT, 28 RepE); names `docs/checkpoint_release/` | approve wording; replace after publication (item 13) | all |
| 11 | Title | `main.tex` | "Reconstruction Is Not Faithfulness: …" kept; it agrees with the "not sufficient" conclusion. Alternative: "Beyond Reconstruction: Evaluating Faithfulness in Sparse Autoencoders" | decide | all |
| 12 | R4 percentage | §5.4 | 17.4 % (layer 8) vs control; numerically resolved (`submission/R4_RESOLUTION.md`; 17.7 % = rounded 0.062 → 0.051) | Professor Jafari to confirm | Prof. Jafari |

## Outstanding before journal submission

| # | Item | What is needed | Who |
|---|---|---|---|
| 13 | Checkpoint archive | PR #67 (merged into `main`) is the operational procedure: 512 OpenWebText-only cleared and staged; 385 withheld. Needed: Zenodo metadata (title, creators, ORCIDs, licence) agreed by all four; publish; download-verify; then the post-publication statement with the verified DOI | all (approval); Aditi (upload) |
| 14 | Journal requirements | requirements supplied 2026-12-05 used as baseline; compliance matrix `submission/JOURNAL_READINESS_CHECKLIST.md`; Elsevier declarations-tool document to be generated by the authors | submitting author |
| 15 | Highlights | `submission/highlights.docx` (5 bullets, 68–82 characters) | all |
| 16 | Cover letter | `submission/COVER_LETTER_DRAFT.md`; the "not under consideration elsewhere" and "all authors approved" statements only after confirmation | Aditi |
| 17 | Code archive | optional release tag / DOI | all |
| 18 | Commit, merge and submit | revision is uncommitted; user commits and merges; corresponding author submits and keeps the confirmation as evidence for the course | user; Aditi |

| 19 | References | APA 7 via biblatex-apa; two decisions outstanding (Engels TMLR year; Vig arXiv vs NeurIPS 2020 version), see `submission/REFERENCE_VERIFICATION_REPORT.md` | authors |
| 20 | Section and route | Mathematical and Computational Analysis; subscription (check fees and institutional agreements) | all |


## Submission update — 2026-12-06

- Original author order retained: Aditi Shukla, Amir Hossein Jafari, Dhruv Rai, Simbarashe Simbanegavi.
- Simbarashe Simbanegavi designated as corresponding author by team agreement.
- Corresponding author email: s.simbanegavi@gwu.edu.
- Corresponding author ORCID: 0009-0007-9645-6748.
- Dhruv Rai approved PR #69 and confirmed his CRediT roles, affiliation and AI declaration.
- Dhruv's requested university email correction has been implemented.
- CI validation passed at the reviewed commit.
- Existing scientific findings and CRediT contributions remain unchanged.
- Aditi is coordinating the Zenodo deposit.
- Simbarashe has registered a Zenodo account.
- Update (2026-12-07): Zenodo v1 published with 512 OpenWebText checkpoints in 11 archives (19.59 GB), under the MIT License. DOI: https://doi.org/10.5281/zenodo.24915440. Release integrity checks passed according to VERIFICATION_REPORT.md.
- Final author approval of the submission version remains required.
- Simbarashe will submit to Neural Networks and retain the official submission confirmation for Blackboard.
- Planned submission date: 2026-12-07.

This update supersedes conflicting administrative details in the historical entries above.