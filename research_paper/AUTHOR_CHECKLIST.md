# Author approvals and submission requirements

Status for the instructor review of 2026-12-01. The manuscript (`research_paper/Latex/`) has no remaining red
`\authortodo` placeholders: the items below were filled with the information supplied by the authors on 2026-11-30, and
what still needs an author's own confirmation or a journal-submission step is listed here rather than in the paper.

## Filled in the manuscript (2026-11-30), still subject to final author approval

| # | Item | Where | Current text | Still needed | Who |
|---|---|---|---|---|---|
| 1 | Corresponding author | `main.tex` (`\corref`, `\cortext`, `\ead`) | Aditi Shukla, as650@gwu.edu | none (supplied) | — |
| 2 | Author e-mails | `main.tex` (`\ead`) | Dhruv Rai, dhruvrai01@gmail.com; Simbarashe Simbanegavi, s.simbanegavi@gwu.edu | Dhruv to decide whether to give an institutional address instead of the personal one | Dhruv |
| 3 | Author order and affiliation | `main.tex` | Shukla, Rai, Simbanegavi; all The George Washington University, Washington, DC, United States | confirm; add a department if wanted | all authors |
| 4 | CRediT statement | `sections/09_declarations.tex` | provisional, repository-audited roles (no Conceptualization, Resources, Supervision or Funding acquisition listed) | each author approves their own roles before submission; decide whether Conceptualization is shared | each author |
| 5 | Competing interests | declarations | "no known competing financial interests or personal relationships" | each author confirms personally | each author |
| 6 | Funding | declarations | "did not receive any specific grant" | confirm that no compute credits or grants (for example AWS or Kaggle) need to be declared | all authors |
| 7 | Acknowledgements | declarations | thanks the DATS 6501 capstone instructor for feedback and guidance (no name; no endorsement implied) | decide whether to name the instructor (with their permission) or thank reviewers or compute providers | all authors |
| 8 | Generative-AI declaration | declarations | AI-assisted tools, including Claude via Claude Code, assisted with code, figures and tables, number and reference checks, documentation and manuscript text; extent of use differed between authors; authors take responsibility; tools are not authors | each author confirms that the description matches their own use (the commit record shows AI-assistant trailers on commits by Aditi and Simbarashe and none on Dhruv's) | each author |

## Outstanding before journal submission

| # | Item | Where | What is needed | Who |
|---|---|---|---|---|
| 9 | Checkpoint archive | data and code availability | the checkpoints are not publicly archived; the paper currently says requests can go to the corresponding author. Archive them (for example Zenodo or Hugging Face, ideally with a DOI; SHA-256 hashes are in `docs/checkpoint_registry.csv`) and update the statement, or confirm the on-request wording | all authors; Aditi to confirm handling requests |
| 10 | Code archive | data and code availability | whether to mint a release DOI for the repository at submission (the URL is already given) | all authors |
| 11 | Highlights | `research_paper/HIGHLIGHTS_DRAFT.md` | approve or edit the five bullets; supply as a separate file at submission | all authors |
| 12 | Title | `main.tex` | keep the current title or adopt "Beyond Reconstruction: Evaluating Faithfulness in Sparse Autoencoders" | all authors |
| 13 | Journal requirements | Elsevier Guide for Authors | confirm the current Neural Networks limits (abstract length: the abstract is about 248 words; highlights; keywords; figure files); the guide could not be read automatically | submitting author |
| 14 | Cover letter and suggested reviewers | submission system | not drafted | submitting author |
