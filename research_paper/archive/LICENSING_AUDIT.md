# Licensing audit for the checkpoint release (draft; nothing here grants permission)

> **Superseded on 2026-12-04** by Aditi Shukla's release handover in PR #67 (branch `checkpoint-release-instructions`, commit `3c3c6e8`, `docs/checkpoint_release/`), whose `LICENSING.md` (checked 2026-12-04) records the licensing review of all 897 checkpoints. Kept as a record; do not use it to upload. Current status: `ARCHIVAL_STATUS.md`.

The repository's MIT licence (`LICENSE`, "Copyright (c) 2026 aditi650") covers the source code. It does **not**
automatically cover model weights; the authors must choose a licence for the checkpoints. Licence terms of third-party
inputs below were **not re-read from their official pages in this session** and must be confirmed before release.

| Input | Role in the checkpoints | Licence (to confirm) | Question for the release |
|---|---|---|---|
| GPT-2 Small (OpenAI) | SAEs are trained on its activations | listed as MIT on the Hub model card; the original GitHub repository uses a "modified MIT" licence | does it permit releasing weights derived from its activations? (expected yes; confirm) |
| OpenWebText (`Skylion007/openwebtext`) | training activations for every in-house SAE | check the dataset card; underlying web text has mixed copyright | weights are not the text, but state the training data |
| Geometry of Truth statements | training data of the IMP-L, TSP-R and TI-1 fine-tunes | check the repository licence of Marks & Tegmark (2023) | attribution requirement |
| RepE-LM prompts (ours) | training data of the R1 pilot (Tier 3) | released with the code (MIT) | — |
| The Pile (uncopyrighted) | evaluation only; not in any weights | — | none |
| Gemma-2-2B, Gemma Scope | evaluation only; **not redistributed** | Gemma Terms of Use; Gemma Scope licence on its Hub card | reference by revision only |
| `gpt2-small-res-jb` | evaluation only; **not redistributed** | its Hub card | reference by revision only |

**Proposed licence for our checkpoints (for author decision):** CC BY 4.0 (attribution; widely used for research data on
Zenodo) or MIT (same as the code). Zenodo requires a licence for every public record.

## Ownership and institutional questions (flagged; not resolved)

* The work was done in the GWU DATS 6501 capstone. Confirm with the course or university whether student research
  outputs need approval before public release, and whether Professor Jafari's co-authorship raises any institutional
  requirement.
* Compute was provided through AWS and Kaggle; confirm that their terms impose no restriction on releasing trained
  weights.
* All four authors must agree to the release, the licence and the creator list.
