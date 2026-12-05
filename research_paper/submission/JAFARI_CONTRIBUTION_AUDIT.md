# Contribution audit: Amir Hossein Jafari (prepared 2026-12-01; provisional)

Purpose: document the basis for Professor Jafari's proposed CRediT roles in the journal manuscript. He agreed during the
2026-12-01 working session to join the publication as a co-author. Roles are provisional until all four authors approve
them. Commit counts were not used.

**Name and affiliation.** Publication name supplied by the authors: Amir Hossein Jafari (the same form appears on the GW
Bulletin faculty listing and on DATS syllabi). The official GW Data Science faculty page
(<https://datasci.columbian.gwu.edu/amir-jafari>, read 2026-12-01) prints "Amir Jafari", "Associate Professor of Data
Science", "Data Science Program", "Columbian College of Arts & Sciences", The George Washington University, with office
address 2036 H St NW, Washington, DC 20052. The manuscript uses "Data Science Program, Columbian College of Arts and
Sciences, The George Washington University, Washington, DC 20052, United States". No street address, qualification,
funding or ORCID was added. ORCID: to be supplied by him.

## Documented involvement

| Date | Record | What it shows |
|---|---|---|
| 2026-09-29 | `docs/RESEARCH_PROGRESS.md` §1 ("responding to Instructor Review #2") | Instructor reviews guided the early project (code organisation, tests, fixed seeds) |
| 2026-11-01 | `docs/2026-11-04_methodology_changes.md`; `docs/2026-11-04_code_audit.md`; `docs/archive/2026-11-04_methodology_review_corrections_report.md`; `docs/RESEARCH_DECISIONS.md` D5, D6 | "Professor review": led to the uninterrupted single-optimiser training protocol (D5), the ±10 % sparsity-matching rule (D6), a causal test with random-direction controls and a positive control ("Professor's causal-control requirement"), a re-examination of his Gemma steering observation ("both signs → TRUE") with matched-norm controls, and the frozen-vs-re-trained probe comparison at layer 10 |
| 2026-11-08 | `docs/RESEARCH_PROGRESS.md` §29 (Instructor Review #8) | Required a multi-layer improvement table and a paper skeleton |
| 2026-11-10 | `docs/DEAD_LATENT_AUDIT.md`; `docs/RESEARCH_PROGRESS.md` §52 | Requested the dead-latent fraction for every base and scaled SAE (reproducibility / diagnostic control) |
| 2026-11 (Review #9) | `docs/RESEARCH_DECISIONS.md` (SVG figures; scope freeze of the Method A extension) | Presentation and scope requirements |
| 2026-11-28 | `docs/REVIEW10_AUDIT.md` (Instructor Review #10) | Required the manuscript in the Neural Networks / elsarticle template (~25 pages, four findings), vector figures, repository organisation |
| 2026-11-29 | Instructor Review #11 (cited in `docs/RESEARCH_PROGRESS.md` §72) | Requirements for the comprehensive final report |
| 2026-12-01 | Manuscript review e-mail and working session (recorded in this revision's response matrix) | Read all 49 pages, checked selected numbers, identified the statistical issues (bootstrap p floor, Holm inconsistency), missing controls (behavioural anisotropic noise, variance-matched enrichment, re-fit under noise), confounds (depth × position; data × width × recipe), the necessity claim, evidence-level wording, Gemma context dependence and the PCA equivalence wording; recommended checkpoint archival and language polishing |

Limitation of this audit: the instructor-review tickets #2–#11 are on the GitHub project board, which this machine cannot
read (`docs/REVIEW10_AUDIT.md` notes the missing `read:project` token scope), and the 2026-12-01 e-mail is known only
from the authors' summary. The table relies on the repository's records of those reviews.

## Proposed CRediT roles

| Role | Basis | Recommendation |
|---|---|---|
| Methodology | 2026-11-01 review: training protocol, sparsity matching, causal random-direction and positive controls, frozen-probe comparison; 2026-12-01 control and statistical recommendations | **Include** |
| Validation | 2026-11-01 code and methodology review leading to corrections; 2026-12-01 checks of numerical results and claims | **Include** |
| Supervision | Instructor of record of the DATS 6501 capstone; Reviews #2–#11 over the project | **Include** |
| Writing – review & editing | 2026-12-01 review of the full manuscript; Review #10 manuscript requirements | **Include** |
| Conceptualization | The original proposal (`proposal.md`) and the 2026-11-08 reframing (D23, "user approved") are recorded as the team's; the four-property framing grew partly out of the 2026-11-01 review (frozen probes, causal controls), but no record attributes the research question to him | **Not included; REQUIRES AUTHOR CONFIRMATION.** Add only if all four authors agree that his input shaped the research question |

## Existing student roles (cross-check)

The student CRediT statements were kept unchanged. They agree with the individual explanations on `main`
(`reports/Progress_Report/2026-11-14_dhruv_retrospective.md`, `2026-11-16_simbarashe_individual_contribution.md`,
`2026-11-13_gpt2_retrospective.md`; Aditi Shukla's explanation is on branch `aditi`) and with the contribution section of
the final report (PR #65). No role was removed or redistributed; no correction is proposed. Each author still confirms
their own roles.
