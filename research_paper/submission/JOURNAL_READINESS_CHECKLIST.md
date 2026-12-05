# Neural Networks submission readiness (prepared 2026-12-01)

## Source of the journal requirements: NOT VERIFIED

The current official Guide for Authors could not be read on 2026-12-01:

| URL | Result (2026-12-01) |
|---|---|
| https://www.sciencedirect.com/journal/neural-networks/publish/guide-for-authors | HTTP 403 (automated access refused) |
| https://www.sciencedirect.com/science/journal/08936080/publish/guide-for-authors | HTTP 403 |
| https://www.elsevier.com/journals/neural-networks/0893-6080/guide-for-authors | 301 redirect to the ScienceDirect page above |
| https://www.sciencedirect.com/journal/neural-networks/about/aims-and-scope; …/open-access-options | HTTP 403 |
| https://www.inns.org/instructions-to-authors | read; an **outdated print-era page** (paper copies, diskettes); it gives 150-word abstracts and 8 keywords for contributed articles, APA references, and mentions no highlights, CRediT, data statement or AI declaration. Not used as the current requirements |

**Action for the submitting author:** open the Guide for Authors in a browser (and the Author Information Pack PDF if
offered), record the date, and fill in the "Requirement" column below. Nothing in this checklist claims compliance with an
unverified requirement.

## Checklist

| Item | Requirement (to verify in the guide) | Manuscript status | Action |
|---|---|---|---|
| Aims and scope | — | Interpretability of neural network representations; fits the journal's general scope as understood by the authors | Confirm |
| Article type | — | Research paper (assumed) | Confirm type and any length limit |
| Length | — | 53 pages: main article pp. 1–29 (text to p. 27, references pp. 27–29), appendices pp. 30–53; 12 figures; 33 tables (3 in the main text, 30 in the appendices) | Check any page or word limit; move appendices to supplementary material if required (keep content) |
| Abstract | Not verified (legacy INNS page: ≤ 150 words) | 250 words | If the limit is lower, shorten; a 150-word version would need author approval |
| Keywords | Not verified (legacy page: 8) | 6 keywords | Adjust to the limit |
| Highlights | Usually 3–5 bullets, ≤ 85 characters each (Elsevier norm; not verified here) | 5 bullets, 68–82 characters (`research_paper/HIGHLIGHTS_DRAFT.md`) | Approve; upload as a separate file |
| Graphical abstract | Not verified | None | Check whether required |
| Title page / authors | — | Four authors, affiliations, e-mails, corresponding author (Aditi Shukla) | All authors approve; add ORCIDs if wanted |
| CRediT | Elsevier journals generally require it | Present; provisional | Each author approves |
| Competing interests | Elsevier declaration (often via a form) | Statement present | Each author confirms, including Professor Jafari |
| Funding | — | "No specific grant" | Confirm no grants or compute credits must be declared |
| Data availability | — | Code and results public; checkpoints not archived (on request) | Decide on archive (`CHECKPOINT_ARCHIVAL_PLAN.md`) |
| Generative-AI declaration | Elsevier policy requires a declaration | Present, before the references | Each author confirms it matches their use |
| Figures | Not verified (formats, resolution) | Vector PDF figures (`research_paper/Latex_Fig_journal/`) | Check accepted formats; supply separately if required |
| Tables | — | Editable LaTeX tables | — |
| References | Not verified | elsarticle-harv author–year; 44 entries, 43 cited | Check required style; drop or cite `neuronpedia` |
| LaTeX | Elsevier provides elsarticle | elsarticle `3p,authoryear` | Upload source + PDF as required |
| Supplementary material | Not verified | None separate | Decide whether appendices stay in the article |
| Peer review / anonymisation | Not verified (single or double anonymised) | Not anonymised (names, repository URL) | If double-anonymised, prepare an anonymised copy and a separate title page |
| Cover letter | — | Draft (`COVER_LETTER_DRAFT.md`) | Approve; confirm declarations |
| Suggested reviewers | Not verified | None | Authors decide |
| Open access / APC | Not verified | — | Decide subscription vs open access; check APC and any GW agreement |
| Preprint policy | Not verified | No preprint posted (to the authors' knowledge) | Check before posting to arXiv |

## Remaining blockers before submission

1. Approval of the manuscript, author order, affiliations and CRediT roles by all four authors.
2. Instructor confirmation of the R4 figure (numerically resolved: 17.4 %; see `R4_RESOLUTION.md`).
3. Verification of the current Guide for Authors (abstract length, highlights, figure files, review type).
4. Checkpoint archive: 512 cleared checkpoints await Zenodo publication (PR #67 handover; merge PR #67 first so the
   release documentation cited in the manuscript is in `main`); 385 withheld pending permissions.
5. Personal confirmations: competing interests, funding, generative-AI use.
6. Commit of the revision and merge into `main` (user's action), then submission by the corresponding author.
