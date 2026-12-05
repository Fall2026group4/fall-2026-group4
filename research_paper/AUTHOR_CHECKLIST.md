# Author approvals and submission requirements

Status after the revision of 2026-12-01 (Professor Jafari's review; not yet committed). The manuscript has no red
`\authortodo` placeholders. Everything below needs an author's confirmation before journal submission. **Submission
requires the approval of all four authors.**

## Approval of the revised manuscript

| Author | Approves manuscript | Approves own CRediT roles | Competing interests | Funding | AI declaration matches own use | ORCID (optional) |
|---|---|---|---|---|---|---|
| Aditi Shukla (corresponding) | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ |
| Amir Hossein Jafari | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ (not supplied) |
| Dhruv Rai | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ |
| Simbarashe Simbanegavi | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ |

## Items filled in the manuscript, subject to approval

| # | Item | Where | Current text | Still needed | Who |
|---|---|---|---|---|---|
| 1 | Author order | `main.tex` | Shukla, Jafari, Rai, Simbanegavi (provisional) | all four approve | all |
| 2 | Corresponding author | `main.tex` | Aditi Shukla, as650@gwu.edu | confirm | Aditi |
| 3 | E-mails | `main.tex` | as650@gwu.edu; ajafari@gwu.edu; dhruvrai01@gmail.com; s.simbanegavi@gwu.edu | Dhruv: personal or institutional address | Dhruv |
| 4 | Affiliations | `main.tex` | students: The George Washington University, Washington, DC, United States; Professor Jafari: Data Science Program, Columbian College of Arts and Sciences, The George Washington University, Washington, DC 20052, United States (from the official GW faculty page, read 2026-12-01) | confirm; students may add a department | all |
| 5 | CRediT | `sections/09_declarations.tex` | Students' roles unchanged; Professor Jafari: Methodology, Validation, Supervision, Writing – review & editing | each author approves; decide on Conceptualization for Professor Jafari (not substantiated by the record; see `submission/JAFARI_CONTRIBUTION_AUDIT.md`) | each author |
| 6 | Competing interests | declarations | "no known competing financial interests or personal relationships" | each author, including Professor Jafari, confirms | each |
| 7 | Funding | declarations | "did not receive any specific grant" | confirm no grants or compute credits (AWS, Kaggle) to declare | all |
| 8 | Acknowledgements | declarations | removed: the only acknowledgement thanked the course instructor, now a co-author | add others (e.g. compute providers) if wanted | all |
| 9 | Generative-AI declaration | declarations | unchanged | each author confirms it matches their own use | each |
| 10 | Data and code availability | declarations | revised 2026-12-04: 897 recovered and verified; 512 prepared for Zenodo, publication pending; 385 withheld (357 GoT, 28 RepE); requests to the corresponding author | approve wording; replace after publication (item 13) | all |
| 11 | Title | `main.tex` | "Reconstruction Is Not Faithfulness: …" kept; it agrees with the "not sufficient" conclusion. Alternative: "Beyond Reconstruction: Evaluating Faithfulness in Sparse Autoencoders" | decide | all |
| 12 | R4 percentage | §5.4 | 17.4 % (layer 8) vs control; numerically resolved (`submission/R4_RESOLUTION.md`; 17.7 % = rounded 0.062 → 0.051) | Professor Jafari to confirm | Prof. Jafari |

## Outstanding before journal submission

| # | Item | What is needed | Who |
|---|---|---|---|
| 13 | Checkpoint archive | PR #67 handover (Aditi): 897 verified; 512 OpenWebText-only cleared and staged; 385 withheld (GoT permission requested; RepE agreement pending). Needed: merge PR #67; agree Zenodo title, creators, ORCIDs and licence (PR #67 suggests MIT and a different title from `archive/CITATION.cff`); publish; then the post-publication statement with the verified DOI. See `archive/ARCHIVAL_STATUS.md` | all (approval); Aditi (upload) |
| 14 | Journal requirements | official Guide for Authors could not be read automatically (HTTP 403); see `submission/JOURNAL_READINESS_CHECKLIST.md` | submitting author |
| 15 | Highlights | `HIGHLIGHTS_DRAFT.md` (5 bullets, 68–82 characters) | all |
| 16 | Cover letter | `submission/COVER_LETTER_DRAFT.md`; the "not under consideration elsewhere" and "all authors approved" statements only after confirmation | Aditi |
| 17 | Code archive | optional release tag / DOI | all |
| 18 | Commit, merge and submit | revision is uncommitted; user commits and merges; corresponding author submits and keeps the confirmation as evidence for the course | user; Aditi |
