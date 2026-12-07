# Data and code availability (2026-12-05)

Text for Editorial Manager's data field; identical in substance to the manuscript's "Data and code availability"
section. Status follows the checkpoint release handover merged in PR #67 (`docs/checkpoint_release/`), which is the
authoritative archival procedure.

> All code, pre-registrations, result files and the scripts that generate every table and figure in this paper are
> available at https://github.com/Fall2026group4/fall-2026-group4. The datasets are public: OpenWebText, the
> uncopyrighted Pile, and the Geometry of Truth statements; the RepE-LM prompts and splits are distributed with the code.
> The Gemma Scope and gpt2-small-res-jb SAEs are publicly available from their authors. The in-house GPT-2 SAE checkpoints
> are not in the repository because of their size. All 897 registered checkpoints have been recovered and verified against
> their registered SHA-256 hashes. Of these, 512 checkpoints trained only on OpenWebText have been prepared for public
> archival on Zenodo and are now publicly available under the MIT License (https://doi.org/10.5281/zenodo.24915440). The remaining 385 checkpoints are temporarily withheld: 357 fine-tuned
> on Geometry of Truth statements, pending clarification of redistribution permissions, and 28 fine-tuned on statements
> from the representation-engineering repository, pending author agreement. The withheld Geometry of Truth checkpoints
> include those behind the truth-focused and truth-subspace fine-tuning results of Section 5.4. The checkpoint registry
> (docs/checkpoint_registry.csv) and the release documentation (docs/checkpoint_release/) describe the verification and
> archival procedures. Requests concerning checkpoint availability may be directed to the corresponding author.

| Item | Status |
|---|---|
| Code, pre-registrations, result files, figure and table scripts | public (GitHub repository) |
| Datasets | public (OpenWebText, The Pile uncopyrighted, Geometry of Truth); RepE-LM prompts in the repository |
| Third-party SAEs | public (Gemma Scope revision `fd571b47…`; `jbloom/GPT2-Small-SAEs`) |
| 897 checkpoints | recovered and hash-verified (reported by Aditi Shukla, PR #67) |
| 512 OpenWebText-only | **Published on Zenodo (v1):** https://doi.org/10.5281/zenodo.24915440 |
| 357 Geometry of Truth | withheld pending redistribution clarification (permission requested from the dataset's authors) |
| 28 RepE | withheld pending author agreement |
| Reproducibility procedures | `docs/checkpoint_release/` (download, verify, Zenodo upload); `research_paper/archive/REPRODUCTION_GUIDE.md` |

After publication: replace "prepared for public archival on Zenodo; their publication is pending" with the verified DOI
(see `research_paper/archive/DATA_AVAILABILITY_STATEMENTS.md`). Never insert a DOI that has not resolved.
