# Upload checklist (Zenodo; to be executed only after author approval)

> **Superseded on 2026-12-04** by Aditi Shukla's release handover in PR #67 (branch `checkpoint-release-instructions`, commit `3c3c6e8`, `docs/checkpoint_release/`), which is the operational procedure for the 512 cleared OpenWebText checkpoints. Kept as a record; do not use it to upload. Current status: `ARCHIVAL_STATUS.md`.

Nothing below has been executed. Steps that cost money or publish data need the authors' explicit go-ahead.

## A. Approvals (all four authors)
- [ ] Release approved; Tier 1 + Tier 2 in v1.0 (Tier 3 optional later)
- [ ] Licence chosen and checked against `LICENSING_AUDIT.md`; institutional questions answered
- [ ] Creator list, order, affiliations and ORCIDs confirmed (`CITATION.cff`, `ARCHIVE_METADATA.md`)
- [ ] Account that will own the record agreed (Zenodo login via ORCID, GitHub or e-mail; an institutional or shared
      account is preferable to a personal one)
- [ ] Access: open or embargoed until acceptance

## B. Locate and verify (machine that holds the files; read-only)
- [ ] Follow the request in `ARCHIVAL_STATUS.md`; confirm instance/volume state without starting anything
- [ ] Repository at a known commit; `research_paper/archive/` present
- [ ] `sha256sum -c research_paper/archive/SHA256SUMS.txt` — every Tier 1 and Tier 2 line `OK`; keep the log
- [ ] Free disk space ≥ 35 GB for the tar files (or write them to an attached volume the authors approve)

## C. Build the packages (no compression; originals unchanged)
```bash
cd <repository root>
python research_paper/archive/build_archive_manifest.py          # refresh manifest from the registry
mkdir -p ~/zenodo_v1 && python - <<'EOF'
import pandas as pd, subprocess
M = pd.read_csv('research_paper/archive/CHECKPOINT_MANIFEST.csv')
M = M[M.release_tier.isin([1, 2]) & M.availability_category.str.startswith('6')]
for (tier, fam), g in M.groupby(['release_tier', 'family']):
    lst = f'/tmp/{fam}.list'
    g.original_path.to_csv(lst, index=False, header=False)
    subprocess.run(['tar', '--create', '--file', f'{__import__("os").path.expanduser("~")}/zenodo_v1/tier{tier}_{fam}.tar',
                    '--files-from', lst], check=True)
EOF
cd ~/zenodo_v1 && sha256sum *.tar > ARCHIVE_SHA256SUMS
for t in *.tar; do tar -tf "$t"; done | wc -l                    # expect 719
```
- [ ] Member-level `SHA256SUMS` regenerated from the actual files and compared with the registry values; any mismatch
      stops the release:
      ```bash
      python -c "import pandas as pd;M=pd.read_csv('research_paper/archive/CHECKPOINT_MANIFEST.csv');print('\n'.join(M[M.release_tier.isin([1,2])&M.availability_category.str.startswith('6')].original_path))" \
        | xargs -d '\n' sha256sum > ~/zenodo_v1/SHA256SUMS
      grep -v '^#' research_paper/archive/SHA256SUMS.txt | sort > /tmp/expected; sort ~/zenodo_v1/SHA256SUMS > /tmp/actual
      comm -13 /tmp/expected /tmp/actual    # must print nothing
      ```
- [ ] Copy README, LICENSE, CITATION.cff, manifest (Tier 1–2 rows), mapping and guide into `~/zenodo_v1/`
- [ ] File count ≤ 100 and total ≤ 50 GB (expected about 19 files, about 33.2 GB)

## D. Sandbox rehearsal
- [ ] Create a sandbox.zenodo.org account and a token with `deposit:write` only
- [ ] `ZENODO_TOKEN=… python research_paper/archive/zenodo_upload.py --sandbox --dir ~/zenodo_v1 --metadata metadata.json`
      with one small file subset (`--only README.md CITATION.cff`) to test the flow

## E. Real deposit (draft only)
- [ ] Token on zenodo.org with `deposit:write` (no `deposit:actions` until publication is approved); store it in the
      environment variable `ZENODO_TOKEN`, never in a file in the repository
- [ ] `python research_paper/archive/zenodo_upload.py --dir ~/zenodo_v1 --metadata metadata.json` → creates a draft,
      reserves a DOI, uploads with size and checksum checks, writes `upload_state.json`; re-running resumes and skips
      files already present with the same checksum
- [ ] Review the draft in the browser: files, sizes, metadata, licence, reserved DOI

## F. Publication (only after all four authors approve the draft)
- [ ] Token with `deposit:actions`
- [ ] `python research_paper/archive/zenodo_upload.py --dir ~/zenodo_v1 --metadata metadata.json --publish
      --confirm-publish <deposition id>`
- [ ] From a different machine, download every tar (or a random sample plus Tier 1 in full), check
      `ARCHIVE_SHA256SUMS`, unpack and check member `SHA256SUMS`; load one SAE per family with the loaders in
      `REPRODUCTION_GUIDE.md`

## G. Integration
- [ ] Replace the manuscript's data-availability statement with the post-publication version
      (`DATA_AVAILABILITY_STATEMENTS.md`) using the **verified** DOI; add the record to the references
- [ ] Record the DOI in `docs/checkpoint_registry.csv` notes, `docs/RESEARCH_PROGRESS.md`, `ARCHIVAL_STATUS.md`
- [ ] Optional: Hugging Face mirror of Tier 1 with a model card that cites the Zenodo DOI
