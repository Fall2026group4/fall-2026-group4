# Checkpoint archival plan (prepared 2026-12-01). Status: OUTSTANDING — nothing has been uploaded or released

> **Superseded on 2026-12-01 by `research_paper/archive/`**, which holds the full inventory (`CHECKPOINT_MANIFEST.csv`,
> 947 rows), tiering, platform verification, reproduction guide, licensing audit and guarded upload script. Current
> status: `research_paper/archive/ARCHIVAL_STATUS.md`. Corrections to this plan: Tier 1 also needs `owt_r2_tspr_base`
> (5 files); TI-1 and E1 are Tier 2; Zenodo allows at most 100 files and 50 GB per record by default (read 2026-12-01),
> so families are packed into uncompressed tar files. This file is kept for the record.

Professor Jafari recommended archiving the SAE checkpoints publicly (Zenodo or Hugging Face). This plan describes what
exists, what the paper may claim now, and the steps and decisions needed before a release. No DOI, repository link or
archive identifier exists yet, and none should be cited until it does.

## 1. What exists

* **Registry:** `docs/checkpoint_registry.csv` lists **897** GPT-2 Small SAE checkpoints (all `d_in = 768`; 542 at 3,072
  and 355 at 12,288 latents), 39.2 GB in total, each with its SHA-256, family, status, layer, architecture, seed and
  training procedure. None is in the Git repository; none exists in this worktree.
* **Copies:** a same-volume tar backup of 656 `*.pt` files (21.7 GB; all 656 members re-hashed and matching; tar SHA-256
  `6162d843…`) was made on 2026-11-13 (`docs/backups/2026-11-13_checkpoint_{manifest.csv,verify.json}`). It is not
  off-machine; the off-machine backup has been open since then (decision D37). Where the checkpoints currently reside,
  and whether all 897 are still present, **must be confirmed by the authors** on the training machine before any upload.
* **Rebuilt checkpoints:** the 108 base SAEs were rebuilt and reproduce the originals
  (`results/openwebtext/rebuild_reproducibility_check/`); later follow-up results use the rebuilt checkpoints.
* **Lost checkpoints:** the TI-2 and TI-4 truth-subspace fine-tunes (18 new checkpoints for TI-4) are recorded as lost
  (`docs/results_registry.md`, PROVENANCE-LIMITED). Their results are not used as evidence in the manuscript.
* **Public SAEs used but not ours:** Gemma Scope (`google/gemma-scope-2b-pt-res`, revision `fd571b47`) and
  `gpt2-small-res-jb`. They are already public and must not be re-uploaded as our assets; the paper cites them.

## 2. Families the manuscript relies on (minimum archive)

| Family (registry) | Status | Count | Size | Used for |
|---|---|---|---|---|
| `owt_uninterrupted` | AUTHORITATIVE | 108 | 2.04 GB | base SAEs, Findings 1–3 |
| `owt_r2_scaled` | AUTHORITATIVE | 39 | 2.44 GB | data-scaled SAEs, width ablation, random-decoder baselines (Finding 4) |
| `owt_r4_kl_finetune` | VALID_SCOPE | 12 | 0.91 GB | behaviour-targeted fine-tune (R4) |
| `got_multilayer_finetune` | PILOT | 81 | 1.53 GB | Method A / IMP-L (Finding 4) |
| `got_tspr_replication` | VALID_SCOPE | 120 | 9.07 GB | truth-subspace penalty (TSP-R) |
| `ti1_tsp_generalisation` | UNREVIEWED | 81 | 6.12 GB | TSP across cells (TI-1) |
| `e1_task_l0_matched_topk` | UNREVIEWED | 36 | 0.68 GB | task-L0-matched TopK (E1) |
| `owt_r2_tspr_base` | VALID_SCOPE | 5 | 0.38 GB | TSP base SAEs |

Total about 23 GB. The registry's `UNREVIEWED` status for TI-1 and E1 should be reviewed before release. Supporting
families (sweeps, pilots, intermediate R2 checkpoints) can follow in a second version.

## 3. What the paper may say now

The current statement is accurate: checkpoints are "not currently held in a public archive", their hashes are in the
registry, and requests go to the corresponding author. It must not say that checkpoints are publicly available until an
archive exists and its identifier has been checked.

## 4. Recommended archive structure

Zenodo (DOI per version, citable; check its current per-record size limit, believed to be 50 GB) is the better fit for a versioned research deposit;
a Hugging Face model repository is better for loading. A Zenodo record with a mirror on Hugging Face is a reasonable
combination. Proposed layout:

```
sae-faithfulness-checkpoints-v1.0/
  README.md                 model card: what each family is, training data (OpenWebText sample, ~100M-token shard),
                            hook (blocks.L.hook_resid_pre), architectures, sparsity, evidence status, known limitations
                            (base SAEs not converged; surrogate JumpReLU; 128-token training context)
  LICENSE                   chosen licence (see §5)
  CITATION.cff              the paper (once published) and the archive
  manifest.csv              subset of docs/checkpoint_registry.csv: path, family, status, layer, architecture, seed,
                            d_sae, target_l0, val/test L0 and EV, size_bytes, sha256
  SHA256SUMS                one line per file, generated from the registry and re-verified after packing
  configs/                  training configuration per family (hyperparameters, seeds, script path and commit hash)
  code/                     pointer to the repository release tag and the loader (src/sae/checkpoint_registry.py)
  checkpoints/<family>/layer_<L>/<architecture>_seed<S>.pt
```

Steps: (1) confirm location and integrity (re-hash every file against the registry); (2) choose families and licence;
(3) tag a repository release and, optionally, mint a Zenodo software DOI for it; (4) build the package and `SHA256SUMS`;
(5) upload as a **draft** record, check the files, then publish; (6) update the manuscript's data-availability statement
with the real DOI and add the archive to the references; (7) record the identifier in `docs/checkpoint_registry.csv` notes
and `docs/RESEARCH_PROGRESS.md`.

## 5. Decisions and approvals needed before release

* **All four authors** agree to release, the families to include and the version label.
* **Licence:** the repository is MIT (copyright line "2026 aditi650"). The authors should decide whether the weights use
  the same licence or a data-style licence (for example CC BY 4.0). The weights are derived from GPT-2 Small (OpenAI,
  modified MIT licence) activations on OpenWebText (a web-text recreation with its own terms); check that both allow
  redistribution of derived weights.
* **Ownership and institution:** confirm whether the GW capstone course or the university has requirements for releasing
  student research outputs, and whether compute-provider terms (AWS, Kaggle) affect redistribution. Professor Jafari's
  agreement as a co-author is needed.
* **Account:** whose Zenodo or Hugging Face account holds the record (an organisation account is preferable to a
  personal one).
* **Timing:** archive before journal submission if the data-availability statement is to cite it; otherwise keep the
  on-request wording and update at revision.
