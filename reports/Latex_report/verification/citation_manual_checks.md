# Manual citation checks (2026-12-01)

`scripts/verify_citations.py` verified 32 of 44 entries automatically against arXiv or Crossref (title, first author,
year) and reached the URL of 4 web resources; see `citation_check.md`. The remaining checks were done by hand from the
same machine, querying only public bibliographic pages (no personal information sent). Results:

| Key | What was checked | Source consulted | Result |
|---|---|---|---|
| saelens2024 | URL and repository title (Python SSL error in the script) | `https://github.com/jbloomAus/SAELens` (HTTP 200) | Verified; the repository now redirects to `decoderesearch/SAELens` (same project). URL in the bibliography still resolves. |
| transformerlens2022 | URL and repository title (Python SSL error) | `https://github.com/TransformerLensOrg/TransformerLens` (HTTP 200) | Verified |
| bricken2023monosemanticity | Title (no URL or identifier in the entry) | `https://transformer-circuits.pub/2023/monosemantic-features/index.html` page title | Verified: "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning" |
| radford2019gpt2 | Existence of the technical report | `https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf` (HTTP 200, PDF) | Verified (no DOI exists) |
| bloom2024gpt2, elhage2021framework, templeton2024scaling, neuronpedia | Page reachable and title | live URLs (HTTP 200) | Verified (titles match the entries) |
| braun2024e2e | Venue NeurIPS 2024 | `https://proceedings.neurips.cc/paper_files/paper/2024` listing | Verified: listed in NeurIPS 2024 proceedings |
| cunningham2023sparse | Venue ICLR 2024 | OpenReview API search | Verified: "ICLR 2024 poster" |
| karvonen2025saebench | Venue and pages | PMLR volume 267 index | Verified: ICML 2025, PMLR 267:29223--29264 |
| wu2025axbench | Venue and pages | PMLR volume 267 index | Verified: ICML 2025, PMLR 267:67035--67080 |
| paulo2024automatic | Venue and pages | PMLR volume 267 index | Verified: ICML 2025, PMLR 267:48393--48421 (pages added to `mybib.bib`) |
| syed2023attribution | Venue, pages and DOI | Crossref `10.18653/v1/2024.blackboxnlp-1.25` | Verified: BlackboxNLP 2024, pp. 407--416, authors Syed, Rager, Conmy |
| meng2022locating | DOI | Crossref `10.52202/068431-1262` (HTTP 200) | Verified |

Year differences flagged by the script (`cunningham2023sparse`, `marks2025sparse`, `paulo2024automatic`,
`syed2023attribution`) are cases where the bibliography gives the venue year and arXiv the preprint year; they are not
errors. No entry could not be verified.
