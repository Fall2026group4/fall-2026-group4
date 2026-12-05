# Missing, reconstructed and unverified checkpoints

> **Update 2026-12-04:** Aditi Shukla reports (PR #67) that all 897 registered checkpoints were located and match their registered SHA-256; the "availability not established" rows below are therefore superseded for the registered set. The 50 TI-2/TI-4 checkpoints remain lost. 385 registered checkpoints are withheld from public release for licensing reasons (`ARCHIVAL_STATUS.md`).

| Group | Count | Category | Detail | Manuscript impact |
|---|---|---|---|---|
| TI-2 TSP-MF fine-tunes | 32 | 5 known missing | lost with EC2 instance storage (`/mnt/scratch`) on 2026-11-22; SHA-256 in `results/geometry_of_truth/tsp_multifamily/ledger.csv` | none (PROVENANCE-LIMITED, not evidence) |
| TI-4 TSP × KL fine-tunes | 18 | 5 known missing | as above; `results/geometry_of_truth/tsp_kl_factorial/ledger.csv` | none |
| Gemma Scope 32k/65k ladder downloads | — | 4 third-party | lost cache copies; re-downloadable by pinned revision | none |
| Kaggle rebuild of the 108 base SAEs | 108 | 3 reconstructed | metric-equivalent (test EV within 0.0013, L0 within 1.19), not byte-identical; hashes not in the registry; current location to be confirmed by Dhruv Rai | none directly (originals are the evidence) |
| All 897 registered checkpoints | 897 | 6 availability not established | hash-verified 2026-11-23 on EBS; not accessible from the 2026-12-01 workstation | release blocked until located |
| `owt_kernel_ste` (Tier 3) | 3 | 6 | no training script in the repository | none |

No checkpoint that a manuscript finding relies on is known to be lost; all of Tier 1 was present and hash-verified on
2026-11-23. Until the team access check (`ARCHIVAL_STATUS.md`) succeeds, their current availability is unconfirmed.
