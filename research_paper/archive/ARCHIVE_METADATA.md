# Archive metadata and platform choice (prepared 2026-12-01; provisional)

> **Superseded on 2026-12-04** by Aditi Shukla's release handover in PR #67 (branch `checkpoint-release-instructions`, commit `3c3c6e8`, `docs/checkpoint_release/`), which is the operational procedure for the 512 cleared OpenWebText checkpoints. Kept as a record; do not use it to upload. Current status: `ARCHIVAL_STATUS.md`.

## Platform facts (official documentation, read 2026-12-01)

| | Zenodo | Hugging Face Hub |
|---|---|---|
| Size limits | "You can upload up to 100 files and a total of 50GB" per record (help.zenodo.org/docs/deposit/create-new-upload/; …/manage-files/); default quota 50 GB per record plus "an additional allowance of up to 150GB" distributable across uploads (help.zenodo.org/docs/deposit/manage-quota/); "Higher quotas can be requested … case-by-case" (about.zenodo.org/policies/) | per file hard limit 500 GB, recommended chunks < 200 GB; < 100k files per repo, ≤ 10k per folder; public storage "best-effort" for free accounts, private 100 GB (huggingface.co/docs/hub/storage-limits) |
| DOI | reservable before publishing; "registered once the record is published"; deleting the draft loses it | can be generated for models and datasets via DataCite; DOI-locked repos have restricted deletion/renaming (huggingface.co/docs/hub/doi) |
| Versioning | each version a new record with its own DOI, linked to the others (help.zenodo.org/docs/deposit/manage-versions/) | Git history; new DOI per version on request |
| Editing after publication | metadata any time; files only within a short window (30 or 45 days, the help pages differ); a published record cannot be deleted by the user | repository can be changed |
| Licence | "Users must specify a license for all publicly available files" | `license:` field in the model card |
| Required metadata | upload_type, publication_date, title, creators, description, access_right; licence if open/embargoed (developers.zenodo.org) | model card recommended |
| Access | open, embargoed, restricted, closed | public, private, gated |
| Preservation | "retained for the lifetime of the repository … CERN … next 20 years at least" (about.zenodo.org/policies/) | no stated preservation commitment on the pages read |
| Cost | no fee stated on the pages read | free public storage (best-effort); paid add-ons listed |
| Testing | sandbox.zenodo.org (separate account and token; test DOIs 10.5072) | — |
| API | token scopes `deposit:write` (cannot publish) and `deposit:actions` (publish); bucket PUT upload | `huggingface_hub` upload, resumable on re-run |

## Recommendation

**Zenodo for the permanent archive and DOI; an optional Hugging Face mirror of Tier 1 for convenient loading, created
after the Zenodo record so both cite the same DOI.**

* Tiers 1 and 2 together are 719 checkpoint files and 33.19 GB (measured registry sizes). The 100-file limit rules out
  uploading individual `.pt` files, so each registry family is packed into one **uncompressed tar** that keeps every
  original file byte-for-byte at its repository path (no format conversion). That gives 11 family archives plus about
  8 metadata files: one Zenodo record within the default 50 GB quota and the 100-file limit.
* Tier 3 (178 available historical files, 6.03 GB) can be a second, linked record later, if the authors want it.
* Tier 4 is referenced by repository ID and revision, not redistributed.
* Hugging Face is not chosen as the only archive because its free public storage is best-effort and it states no
  preservation commitment.

## Proposed record layout (version 1.0.0)

```
README.md                      archive overview (from MODEL_CARDS.md, REPRODUCTION_GUIDE.md, ENVIRONMENT.md)
LICENSE                        chosen licence text
CITATION.cff
CHECKPOINT_MANIFEST.csv        released rows only, with hashes re-verified at packing time
SHA256SUMS                     member-level sums (every .pt) regenerated from the actual files
ARCHIVE_SHA256SUMS             sums of the tar files themselves
EXPERIMENT_CHECKPOINT_MAPPING.csv
REPRODUCTION_GUIDE.md
tier1_owt_uninterrupted.tar    2.04 GB  (108 base SAEs)
tier1_owt_r2_scaled.tar        2.44 GB  (39)
tier1_owt_r4_kl_finetune.tar   0.91 GB  (12)
tier1_got_multilayer_finetune.tar 1.53 GB (81)
tier1_got_tspr_replication.tar 9.07 GB  (120)
tier1_owt_r2_tspr_base.tar     0.38 GB  (5)
tier2_ti1_tsp_generalisation.tar 6.12 GB (81)
tier2_e1_task_l0_matched_topk.tar 0.68 GB (36)
tier2_owt_r2_scaled_intermediate.tar 7.31 GB (117)
tier2_owt_sweep_1000.tar       2.04 GB  (108)
tier2_owt_resume_layer6.tar    0.68 GB  (12)
```

## Zenodo metadata (draft; every field subject to author approval)

* **upload_type:** dataset
* **title:** Reconstruction Is Not Faithfulness: Evaluating Information, Behavioural, and Causal Preservation in Sparse
  Autoencoders — Research Checkpoints and Reproducibility Artifacts
* **creators (order):** Shukla, Aditi (The George Washington University); Jafari, Amir Hossein (The George Washington
  University); Rai, Dhruv (The George Washington University); Simbanegavi, Simbarashe (The George Washington
  University). ORCIDs only if supplied.
* **description:** sparse-autoencoder checkpoints for GPT-2 Small (ReLU, TopK, JumpReLU, BatchTopK; 3,072 and 12,288
  latents) trained on OpenWebText activations at `blocks.L.hook_resid_pre`, with fine-tuned variants, as used in the
  article; integrity hashes, experiment mapping and reproduction guide; code at
  https://github.com/Fall2026group4/fall-2026-group4.
* **access_right:** open (or embargoed until the article's acceptance, if the authors prefer)
* **license:** to be chosen (`LICENSING_AUDIT.md`)
* **keywords:** sparse autoencoders; mechanistic interpretability; GPT-2; faithfulness; reproducibility
* **related_identifiers:** `isSupplementTo` the GitHub repository (and later the article DOI); `isDerivedFrom` GPT-2
* **version:** 1.0.0
* **contact:** Aditi Shukla (corresponding author), as650@gwu.edu
* **funding:** none declared (as in the manuscript; confirm)
