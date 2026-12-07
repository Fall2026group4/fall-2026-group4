# SAE checkpoint release: handover to the team

Everything needed to get the trained SAE checkpoints onto the **Capstone EC2 instance**, verify them, and archive
them on **Zenodo**, without anyone needing access to the S3 bucket where they are staged.

## What is available
| | Archives | Checkpoints | Size | Where |
|---|---|---|---|---|
| **Shared now** (licence-cleared, OpenWebText-only SAEs) | 11 `.tar` | 512 | 19.59 GB | Private S3 staging. Reached through a private download script with temporary links that Aditi sends you directly |
| **Held back** (fine-tuned on Geometry-of-Truth / RepE data) | 10 `.tar` | 385 | 19.63 GB | Not shared. Kept on the Deep Learning EC2 instance until permissions are settled: see [LICENSING.md](LICENSING.md) |

All 897 checkpoints are listed, with provenance, status and SHA-256, in [`docs/checkpoint_registry.csv`](../checkpoint_registry.csv).
The 512 shared checkpoints were verified after upload: every archive and every checkpoint was re-downloaded and matched the registry's SHA-256
(512/512, 0 problems).

## Files in this folder
| File | Purpose |
|---|---|
| [DOWNLOAD_ON_CAPSTONE_EC2.md](DOWNLOAD_ON_CAPSTONE_EC2.md) | Step 1: get the private script onto the Capstone instance and download the archives |
| [VERIFY.md](VERIFY.md) | Step 2: verify archives and checkpoints, and test-load an SAE |
| [ZENODO_UPLOAD.md](ZENODO_UPLOAD.md) + [zenodo_upload.sh](zenodo_upload.sh) | Step 3: upload to Zenodo straight from the Capstone instance |
| [LICENSING.md](LICENSING.md) | Licensing status of all 897 checkpoints (what may be published) |
| [ARCHIVES.md](ARCHIVES.md) | What each archive contains |
| `MANIFEST_shared.csv` | One row per shared checkpoint: archive, family, status, layer, architecture, size, SHA-256 |
| `ARCHIVE_CONTENTS.csv` | Which archive holds each of the 897 checkpoints (shared and held back) |
| `SHA256SUMS_archives.txt` | SHA-256 of all 21 archives (`sha256sum -c --ignore-missing`) |
| `SHA256SUMS_checkpoints.txt` | SHA-256 of all 897 `.pt` files (identical to the registry) |

## Security rules
* The download script contains **temporary private links**. Anyone holding it can download until it expires.
  Share it only by direct message or email, and **never commit it** to this repository or post it.
* Never commit `.tar` or `.pt` files. Download outside the repository folder (CI rejects `.pt` files anyway).
* Zenodo tokens go in an environment variable, never in a file in this repository.

## Published release (2026-12-07)

The v1 dataset is publicly available on Zenodo:

- DOI: https://doi.org/10.5281/zenodo.24915440
- Checkpoints: 512 OpenWebText-trained SAEs
- Archives: 11
- Total archive size: 19.59 GB
- License: MIT
- Integrity: 512/512 checkpoint and 11/11 archive SHA-256 checks passed, as documented in the release verification report.
- Withheld: 385 checkpoints (357 Geometry of Truth and 28 RepE), pending redistribution clearance.

