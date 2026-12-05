# Research checkpoints and reproducibility artifacts: archive preparation

> **2026-12-04:** the operational release procedure is Aditi Shukla's PR #67 (`docs/checkpoint_release/`): 512 OpenWebText-only checkpoints cleared and staged, 385 withheld, Zenodo publication pending. In this folder, `zenodo_upload.py`, `UPLOAD_CHECKLIST.md` and the tier/packaging plan of `ARCHIVE_METADATA.md` are superseded; `CHECKPOINT_MANIFEST.csv` is a 2026-12-01 snapshot whose availability column predates the recovery report. See `ARCHIVAL_STATUS.md`.

Proposed archive title: **Reconstruction Is Not Faithfulness: Evaluating Information, Behavioural, and Causal
Preservation in Sparse Autoencoders — Research Checkpoints and Reproducibility Artifacts**

This folder prepares a public, versioned archive of the in-house GPT-2 Small sparse-autoencoder (SAE) checkpoints behind
the journal manuscript (`research_paper/Latex/`). **Nothing has been uploaded or published.** The checkpoint binaries are
not in this repository and must not be added to it. Current status: `ARCHIVAL_STATUS.md`.

| File | Content |
|---|---|
| `ARCHIVAL_STATUS.md` | status, tier counts, the team access request with read-only commands |
| `CHECKPOINT_MANIFEST.csv` | one row per checkpoint (897 registered + 50 known lost): tier, experiment, architecture, layer, width, sparsity, seed, original path, size, **expected** SHA-256, verification status, location, availability category |
| `SHA256SUMS.txt` | expected SHA-256 values (sha256sum format) from the registry — historical, not re-verified |
| `EXPERIMENT_CHECKPOINT_MAPPING.csv` | checkpoint families → experiments → manuscript findings |
| `tier_summary.csv` | counts and measured sizes per release tier |
| `build_archive_manifest.py` | regenerates the four files above from committed records |
| `REPRODUCTION_GUIDE.md` | how to obtain, verify, load and evaluate the checkpoints and rebuild tables and figures |
| `MODEL_CARDS.md` | per-family model cards |
| `ENVIRONMENT.md` | software, hardware and pinned model and dataset revisions |
| `LICENSING_AUDIT.md` | licences of inputs and of the proposed release; open questions |
| `MISSING_CHECKPOINTS.md` | lost, rebuilt and unverified checkpoints |
| `CITATION.cff` | provisional citation metadata (no DOI) |
| `ARCHIVE_METADATA.md` | Zenodo and Hugging Face metadata, platform limits, recommended layout |
| `UPLOAD_CHECKLIST.md` | step-by-step procedure from verification to publication |
| `zenodo_upload.py` | guarded upload script (draft by default; never runs automatically) |
| `DATA_AVAILABILITY_STATEMENTS.md` | current and post-publication manuscript statements |

Creators (provisional, in order; subject to approval by all four): Aditi Shukla (corresponding), Amir Hossein Jafari,
Dhruv Rai, Simbarashe Simbanegavi — The George Washington University.

Security note for users of the archive: the checkpoints are PyTorch pickles loaded with `torch.load(...,
weights_only=False)` by the repository's loaders. Load them only after verifying their SHA-256 against the published
`SHA256SUMS`.
