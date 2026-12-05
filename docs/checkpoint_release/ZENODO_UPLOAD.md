# Step 3: upload to Zenodo (from the Capstone instance, no laptop download)

**Before you start:** agree as a team on the title, author list (with ORCIDs) and description. **A published Zenodo record
cannot be deleted, and its files cannot be changed** (only a new version can be made). Upload only the 11 shared
archives. The 10 held-back archives must not go to Zenodo until [LICENSING.md](LICENSING.md) says they are cleared.

## 3.1 Get a token (once)
1. Sign in at https://zenodo.org (for a practice run, use https://sandbox.zenodo.org, which needs its own account and token).
2. Account → **Applications** → **Personal access tokens** → New token. Scopes: `deposit:write` and `deposit:actions`.
3. Copy it **once** into the terminal on the Capstone instance (do not save it in the repository):
   ```bash
   read -rsp "Zenodo token: " ZENODO_TOKEN && export ZENODO_TOKEN && echo
   ```

## 3.2 Upload (in `~/sae_checkpoints/sae_release`, inside `tmux`)
```bash
cd ~/sae_checkpoints/sae_release
# optional practice run first:  export ZENODO_URL=https://sandbox.zenodo.org
bash <path-to-repo>/docs/checkpoint_release/zenodo_upload.sh
```
The script:
* refuses held-back archives, requires all 11 shared archives, and re-checks their SHA-256 before uploading anything;
* creates a **draft** (it never publishes) and prints its id;
* uploads 20 files (19.6 GB): 11 archives, `README.md`, `ARCHIVES.md`, `MANIFEST_shared.csv`, `checkpoint_registry.csv`,
  `ARCHIVE_CONTENTS.csv`, both SHA256SUMS files, `LICENSE`, and `sae_loading.zip` (the loader code; Zenodo file names
  cannot contain `/`);
* checks the MD5 that Zenodo reports for every file against the local file;
* can be rerun if interrupted: `export ZENODO_DEPOSITION_ID=<printed id>`, then run it again. Uploaded files are skipped.

It must end with `ALL 20 FILES UPLOADED AND CHECKSUM-VERIFIED into draft <id> (not published).`

**Web alternative:** Zenodo → **New upload** → drag in the same 20 files. The browser often fails on multi-GB files, so the
script is recommended.

## 3.3 Metadata (web interface, on the draft)
| Field | Suggested value |
|---|---|
| Resource type | Dataset, or Model if offered |
| Title | Agree as a team (e.g. "Sparse autoencoder checkpoints for GPT-2 small: reconstruction and truth preservation, fall-2026-group4") |
| Creators | All authors, in the paper's order, with affiliations and ORCIDs |
| Description | Paste `README.md` from the download (status meanings, loading, verification); say that 385 further checkpoints are withheld pending dataset permissions |
| Licence | MIT |
| Version | `v1` |
| Keywords | sparse autoencoders; mechanistic interpretability; GPT-2; OpenWebText; truth representations |
| Related identifiers | GitHub repository (is supplemented by); paper/report (is supplement to); GPT-2 and OpenWebText (references) |
| Funding / communities | Optional |

Then **Preview**. Publish only when the team agrees. Afterwards, put the DOI in the paper's data-availability statement
(`research_paper/AUTHOR_CHECKLIST.md`, item 9) and in this folder's README.

## Limits
Zenodo's default per record is 50 GB and 100 files; this upload uses 19.6 GB and 20 files. Adding the 385 held-back
checkpoints later (19.6 GB, 10 archives) still fits, either as a **new version** of the same record or as its own record.
