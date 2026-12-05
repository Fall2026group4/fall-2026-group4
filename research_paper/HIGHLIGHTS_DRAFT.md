# Research highlights: DRAFT for author approval (revised 2026-12-01)

Revised after Professor Jafari's review of 2026-12-01; checked on 2026-12-05 against the Neural Networks requirements
supplied by the authors (3–5 bullets, at most 85 characters each including spaces, supplied as a separate editable file).
All five comply (68–82 characters). Editable file for upload: `research_paper/submission/highlights.docx`. Each bullet
restates a claim of the manuscript (section in brackets) and adds nothing. Status: awaiting approval by all four authors.

| # | Highlight | Characters | Source |
|---|---|---|---|
| 1 | Reconstruction error tracks SAE splice damage within a layer of GPT-2 Small | 75 | §5.1 |
| 2 | Spliced SAE errors usually harm prediction more than isotropic noise of equal norm | 82 | §5.1 |
| 3 | Estimated truth-information loss depends strongly on the reader used | 68 | §5.2 |
| 4 | Reconstructions carry most of one causal effect early, about two-thirds later | 77 | §5.3 |
| 5 | Retraining at scale improves reconstruction and behaviour, not truth decoding | 77 | §5.4 |

Plain-text version for the submission system:

* Reconstruction error tracks SAE splice damage within a layer of GPT-2 Small
* Spliced SAE errors usually harm prediction more than isotropic noise of equal norm
* Estimated truth-information loss depends strongly on the reader used
* Reconstructions carry most of one causal effect early, about two-thirds later
* Retraining at scale improves reconstruction and behaviour, not truth decoding

Changes from the 2026-11-30 draft: bullet 1 no longer says reconstruction error does not predict truth loss (the
relationship is not identifiable); bullet 2 names the isotropic reference and drops "in two models" (Gemma holds at
1,024 tokens only); bullet 3 drops PCA; bullet 4 says "one" effect; bullet 5 attributes the gain to retraining at scale
(data, width and recipe changed together) and says "truth decoding" rather than "truth information".
