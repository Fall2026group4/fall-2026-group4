# Research highlights: DRAFT for author approval (revised 2026-12-01)

Revised after Professor Jafari's review of 2026-12-01; checked on 2026-12-05 against the Neural Networks requirements
supplied by the authors (3–5 bullets, at most 85 characters each including spaces, supplied as a separate editable file).
Revised 2026-12-05 after Professor Jafari's final corrections; all five comply (77–83 characters). Editable file for upload: `research_paper/submission/highlights.docx`. Each bullet
restates a claim of the manuscript (section in brackets) and adds nothing. Status: awaiting approval by all four authors.

| # | Highlight | Characters | Source |
|---|---|---|---|
| 1 | Within-layer reconstruction error tracks splice damage, mainly across architectures | 83 | §5.1 |
| 2 | Spliced SAE errors usually harm prediction more than isotropic noise of equal norm | 82 | §5.1 |
| 3 | Measured truth decodability after reconstruction depends strongly on the reader | 79 | §5.2 |
| 4 | Reconstructions carry most of one causal effect early, about two-thirds later | 77 | §5.3 |
| 5 | Scaling helps reconstruction and behaviour; truth-decodability null is underpowered | 83 | §5.4 |

Plain-text version for the submission system:

* Within-layer reconstruction error tracks splice damage, mainly across architectures
* Spliced SAE errors usually harm prediction more than isotropic noise of equal norm
* Measured truth decodability after reconstruction depends strongly on the reader
* Reconstructions carry most of one causal effect early, about two-thirds later
* Scaling helps reconstruction and behaviour; truth-decodability null is underpowered

Changes from the 2026-11-30 draft: bullet 1 no longer says reconstruction error does not predict truth loss (the
relationship is not identifiable); bullet 2 names the isotropic reference and drops "in two models" (Gemma holds at
1,024 tokens only); bullet 3 drops PCA; bullet 4 says "one" effect; bullet 5 attributes the gain to retraining at scale
(data, width and recipe changed together) and says "truth decoding" rather than "truth information".
