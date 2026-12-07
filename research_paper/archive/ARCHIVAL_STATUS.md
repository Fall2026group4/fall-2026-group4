# Checkpoint archival status (updated 2026-12-04)

**Operational handover:** Aditi Shukla's release documentation in PR #67 (branch `checkpoint-release-instructions`,
commit `3c3c6e8`, folder `docs/checkpoint_release/`; not yet merged). It is the procedure for the currently cleared
archives. The upload tooling and the 719-checkpoint plan prepared in this folder on 2026-12-01 are **superseded** and kept
only as a record (see the end of this file).

## Current release plan (PR #67)

| Group | Checkpoints | Archives | Size | Status |
|---|---:|---:|---:|---|
| Trained on OpenWebText only | 512 | 11 | 19.59 GB | cleared by the team's licensing review; staged privately; **Zenodo publication pending** |
| Fine-tuned on Geometry of Truth statements | 357 | 9 | 19.10 GB | **withheld**: the dataset repository specifies no licence; permission requested from its authors |
| Fine-tuned on representation-engineering statements | 28 | 1 | 0.53 GB | **withheld**: upstream repository is MIT-licensed; the authors have not yet agreed to publish |
| **Total** | **897** | **21** | **39.22 GB** | no public deposit exists; no DOI |

The withheld Geometry of Truth set includes two families behind manuscript Finding 4: `got_multilayer_finetune` (81,
Method A / IMP-L) and `got_tspr_replication` (120, truth-subspace penalty). All other Tier 1 families (`owt_uninterrupted`,
`owt_r2_scaled`, `owt_r4_kl_finetune`, `owt_r2_tspr_base`) are in the 512 cleared checkpoints.

## Status against the defined categories

| Status | Reached? | Basis |
|---|---|---|
| INVENTORY COMPLETED | Yes | registry (897) and PR #67 `ARCHIVE_CONTENTS.csv` |
| FILES LOCATED | Yes (reported) | Aditi: 512 staged in private S3; 385 kept on the Deep Learning EC2 instance |
| INTEGRITY VERIFIED | Yes (reported by Aditi) | see below |
| ARCHIVE PACKAGE PREPARED | Yes for the 11 cleared archives (reported) | PR #67 |
| AWAITING TEAM ACCESS | No longer for the cleared set | |
| AWAITING AUTHOR APPROVAL | **Yes** | Zenodo title, creators, ORCIDs, licence, publication; RepE release; GoT permission |
| READY FOR UPLOAD | Cleared set: pending author approval of the metadata | |
| PUBLICLY ARCHIVED AND VERIFIED | **No** | no Zenodo record published |

The instructor's archival request (response matrix item L) is **not resolved** until the record is public and its files
have been downloaded and checked.

## What was verified, and by whom

**Reported by Aditi Shukla (PR #67 and her handover; not repeated in this session):** all 897 registered checkpoints match
their registered SHA-256; all 21 archives were dry-run packed and re-hashed against the registry; the 11 privately staged
OpenWebText archives were downloaded again and verified (512/512 checkpoint hashes, 11/11 archive hashes); the 512 are
cleared for public archival by the team's licensing review; Dr. Samuel Marks (co-author of The Geometry of Truth and
maintainer of its repository) has been contacted for permission.

**Checked independently in this session (2026-12-04, from committed files only; no checkpoint or archive bytes were
accessible):**
* `docs/checkpoint_registry.csv` at `3c3c6e8` is identical to this branch's registry (paths and hashes).
* `docs/checkpoint_release/SHA256SUMS_checkpoints.txt` lists the same 897 paths with identical SHA-256 values (0
  mismatches).
* `ARCHIVE_CONTENTS.csv` assigns all 897 checkpoints to 21 archives: OpenWebText 512 in 11 (19.59 GB), Geometry of Truth
  357 in 9 (19.10 GB), RepE 28 in 1 (0.53 GB); 512 + 357 + 28 = 897; sizes from the registry sum to 39.22 GB.
* `MANIFEST_shared.csv` has 512 rows, all from OpenWebText-only families; `SHA256SUMS_archives.txt` lists 21 archives.

## Remaining steps (owner)

1. Merge PR #67 after review, so the release documentation the manuscript refers to is in `main` (team).
2. Agree the Zenodo metadata (title, creators in paper order, ORCIDs, licence, description stating that 385 checkpoints are
   withheld) (all four authors).
3. Upload the 11 cleared archives to a Zenodo **draft** with `docs/checkpoint_release/zenodo_upload.sh` (Aditi's script),
   review, then publish on the authors' decision (Aditi).
4. Download from the published record and verify the hashes (anyone).
5. Replace the manuscript's data-availability statement with the post-publication wording and the verified DOI
   (`DATA_AVAILABILITY_STATEMENTS.md`).
6. Geometry of Truth permission (awaiting reply) and RepE author agreement; then a new Zenodo version for the 385.

## Superseded material in this folder (kept as a record, not to be used for uploading)

`zenodo_upload.py`, `UPLOAD_CHECKLIST.md` and the packaging and tier plan in `ARCHIVE_METADATA.md` (Tiers 1–2: 719
checkpoints, 33.2 GB, prepared 2026-12-01 when no file was accessible) are superseded by PR #67. The 719-checkpoint plan
grouped checkpoints by manuscript relevance; the current plan groups them by licensing status (512 cleared now, 385
withheld). `CHECKPOINT_MANIFEST.csv`, `EXPERIMENT_CHECKPOINT_MAPPING.csv`, `REPRODUCTION_GUIDE.md`, `MODEL_CARDS.md` and
`ENVIRONMENT.md` remain useful as manuscript-side documentation.
