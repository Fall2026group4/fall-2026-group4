# Reference verification report (2026-12-05; branch `paper/neural-networks-submission-prep`)

Bibliography: `research_paper/Latex/references.bib`, rendered in APA 7 by biblatex-apa (biber). 45 entries, all cited
(44 earlier entries − Neuronpedia + OpenWebText + PyTorch). Every change below was checked on 2026-12-05 against an
authoritative source; nothing was taken from memory. Sources were queried read-only with a generic client name.

## Method
* arXiv abstract pages (title, authors, first-version year, DataCite DOI `10.48550/arXiv.<id>`): all 28 arXiv-linked papers.
* Crossref API by DOI and by exact-title search (only exact title matches accepted).
* ACL Anthology, PMLR v267 paper pages, NeurIPS proceedings pages, OpenReview API (venue fields).
* Web resources loaded on 2026-12-05 (used as access dates): transformer-circuits.pub (3 pages), OpenAI GPT-2 PDF,
  Hugging Face model page and API, SAELens and TransformerLens GitHub READMEs, OpenWebText project page, Distill.
* Blocked or rate-limited and therefore not used: DBLP (anti-bot page), Semantic Scholar API (HTTP 429).

## Changes

| Key | Before | After | Source |
|---|---|---|---|
| azaria2023internal | arXiv preprint | Findings of ACL: EMNLP 2023, 967–976, doi 10.18653/v1/2023.findings-emnlp.68 | Crossref |
| belinkov2021probing | arXiv preprint (2021) | Computational Linguistics 48(1), 207–219 (2022), doi 10.1162/coli_a_00422 | Crossref |
| burns2022discovering | arXiv preprint (2022) | ICLR 2023 (poster), openreview.net/forum?id=ETKGuby0hcs | OpenReview API |
| gao2024scaling | arXiv preprint (2024) | ICLR 2025 (oral), openreview.net/forum?id=tcsZt9ZNKD | OpenReview API |
| hewitt2019control | arXiv preprint | EMNLP-IJCNLP 2019, 2733–2743, doi 10.18653/v1/D19-1275 | Crossref |
| kantamneni2025useful | arXiv preprint | ICML 2025, PMLR 267, 29018–29049 | PMLR page; OpenReview |
| li2023inference | arXiv preprint | NeurIPS 36 (2023), 41451–41530, doi 10.52202/075280-1797 | Crossref |
| gemmascope2024 | arXiv preprint | BlackboxNLP 2024, 278–300, doi 10.18653/v1/2024.blackboxnlp-1.19 | Crossref |
| makelov2024principled | arXiv preprint (2024) | ICLR 2025 (poster), openreview.net/forum?id=1Njl73JKjB | OpenReview API |
| marks2023geometry | arXiv preprint (2023) | COLM 2024, openreview.net/forum?id=aajyHYjjsk | OpenReview API |
| wang2022interpretability | arXiv preprint (2022) | ICLR 2023 (poster), openreview.net/forum?id=NpsVSN6o4ul | OpenReview API v1 |
| zhang2023patching | arXiv preprint (2023) | ICLR 2024 (poster), openreview.net/forum?id=Hf17y6u9BC | OpenReview API |
| braun2024e2e | NeurIPS (no pages, arXiv note) | NeurIPS 37 (2024), 107286–107325, doi 10.52202/079017-3408 | Crossref |
| cunningham2023sparse | ICLR (arXiv note) | ICLR 2024 (poster), OpenReview URL | OpenReview API |
| marks2025sparse | ICLR 2025 (arXiv note) | ICLR 2025 (oral), OpenReview URL | OpenReview API |
| meng2022locating | NeurIPS 35, doi | + pages 17359–17372 | Crossref |
| karvonen2025saebench, paulo2024automatic, wu2025axbench | ICML 2025 | + PMLR 267 series, volume and paper URL (pages unchanged) | PMLR pages |
| olah2020zoom | Distill, doi | + volume 5, issue 3 | Crossref |
| olshausen1996emergence | Nature 381, 607–609 | + issue 6583 | Crossref |
| 14 arXiv-only preprints | "arXiv preprint arXiv:ID" | APA preprint form with DataCite DOI | arXiv pages |
| elhage2022toy, elhage2021framework, templeton2024scaling | truncated with "others" | full author lists (16, 25, 26); APA prints the first 19 and the last | arXiv page; transformer-circuits.pub pages |
| bricken2023monosemanticity, elhage2021framework, templeton2024scaling | no URL or date | URL, publication date, access date 2026-12-05 | pages loaded 2026-12-05 |
| radford2019gpt2 | "OpenAI Technical Report" | technical report, OpenAI, URL, access date | PDF loaded 2026-12-05 |
| bloom2024gpt2 | title of an unverified blog post + annotation | Hugging Face model repository `GPT2-Small-SAEs` (created 2024-01-31), URL, access date | HF page and API |
| saelens2024 | jbloomAus URL + annotation | README citation; repository now at github.com/decoderesearch/SAELens; access date | GitHub README |
| transformerlens2022 | annotation note | README citation, access date | GitHub README |
| gokaslan2019openwebtext | — (dataset uncited) | Gokaslan & Cohen (2019), OpenWebText corpus, project URL; cited in §4.2 | project page |
| paszke2019pytorch | — (PyTorch uncited) | NeurIPS 32 (2019), 21 authors, proceedings URL; cited in App. J | NeurIPS proceedings page |
| neuronpedia | uncited entry | removed (not used in the manuscript) | — |

## Kept as preprints, with reasons
* `alain2016probes`, `bussmann2024batchtopk` (only a NeurIPS 2024 workshop poster on OpenReview), `chaudhary2024evaluating`,
  `elhage2022toy`, `gao2020pile`, `gemmateam2024gemma2`, `heimersheim2024patching`, `karvonen2025kl`,
  `korznikov2026random`, `makhzani2013ksparse`, `rajamanoharan2024jumping` (OpenReview shows a rejected ICLR 2025
  submission), `zou2023representation`: no peer-reviewed version found on Crossref or OpenReview.
* `engels2024darkmatter`: OpenReview shows "Accepted by TMLR", but the publication year could not be retrieved
  (OpenReview returned HTTP 403). **Outstanding:** confirm the TMLR year and update the entry.
* `vig2020causal`: the NeurIPS 2020 paper by an overlapping team has a different title ("Investigating gender bias in
  language models using causal mediation analysis") and 7 rather than 9 authors. It was **not** substituted. **Outstanding:**
  the authors decide which version they cite.

## Outstanding verification list
1. Engels et al.: TMLR year (and URL) for the published version.
2. Vig et al.: choose the arXiv report (cited) or the NeurIPS 2020 paper (different title and authors).
3. OpenWebText: the Hugging Face card lists four authors (adds Pavlick, Tellex); the project page lists two. The project
   page's citation is used; confirm.
4. Makhzani & Frey: arXiv shows a DBLP ICLR 2014 listing that could not be opened (DBLP blocked); kept as arXiv.
5. Elsevier Editorial Manager compatibility of biblatex/biber (see `JOURNAL_READINESS_CHECKLIST.md`); fallback: restore
   `elsarticle-harv` (two lines in `main.tex`; the .bib stays usable, though @online/@dataset/@software entries then
   need BibTeX equivalents).
