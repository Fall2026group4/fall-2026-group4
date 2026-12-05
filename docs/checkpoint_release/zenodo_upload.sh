#!/usr/bin/env bash
# Upload the shared SAE checkpoint release to a Zenodo DRAFT. It never publishes: you add metadata and press
# Publish in the web interface after the team agrees.
#
# Run inside the downloaded sae_release/ folder (see DOWNLOAD_ON_CAPSTONE_EC2.md):
#   export ZENODO_TOKEN=...                          # Zenodo > Account > Applications > Personal access token
#                                                    #   scopes: deposit:write, deposit:actions. Never commit or post it.
#   export ZENODO_URL=https://sandbox.zenodo.org     # optional practice run (needs a sandbox token); default zenodo.org
#   export ZENODO_DEPOSITION_ID=1234567              # optional: resume into an existing draft (id is printed on first run)
#   bash <repo>/docs/checkpoint_release/zenodo_upload.sh
#
# Safe to rerun: files already in the draft with the same MD5 are skipped. Held-back archives are refused.
set -euo pipefail
: "${ZENODO_TOKEN:?export ZENODO_TOKEN first (see the header of this script)}"
API="${ZENODO_URL:-https://zenodo.org}/api"
AUTH=(-H "Authorization: Bearer ${ZENODO_TOKEN}")
json() { python3 -c "import json,sys; d=json.load(sys.stdin); print($1)"; }
md5() { if command -v md5sum >/dev/null; then md5sum "$1" | cut -d' ' -f1; else md5 -q "$1"; fi; }

[ -f SHA256SUMS_archives.txt ] && [ -f checkpoint_registry.csv ] || { echo "Run this inside the sae_release/ folder."; exit 1; }

# 1. Only licence-cleared archives, all present and intact.
for f in gpt2-small_*.tar; do
  case "$f" in *geometry_of_truth*|*_repe_*) echo "REFUSING: $f is held back (see LICENSING.md)."; exit 1;; esac
done
n=$(ls gpt2-small_*.tar | wc -l | tr -d ' ')
[ "$n" -eq 11 ] || { echo "Expected the 11 shared archives, found $n."; exit 1; }
echo "Checking SHA-256 of the archives..."
if ! sha256sum -c --ignore-missing --quiet SHA256SUMS_archives.txt; then echo "ARCHIVE CHECKSUM FAILED: re-download before uploading."; exit 1; fi
echo "archives OK"

# 2. Zenodo file names cannot contain '/': bundle the loader code.
rm -f sae_loading.zip && python3 -m zipfile -c sae_loading.zip sae_loading/
FILES=(gpt2-small_*.tar README.md ARCHIVES.md MANIFEST_shared.csv checkpoint_registry.csv ARCHIVE_CONTENTS.csv
       SHA256SUMS_archives.txt SHA256SUMS_checkpoints.txt LICENSE sae_loading.zip)

# 3. Create a draft, or reuse one.
if [ -n "${ZENODO_DEPOSITION_ID:-}" ]; then
  DEP=$(curl -sSf "${AUTH[@]}" "$API/deposit/depositions/$ZENODO_DEPOSITION_ID")
else
  DEP=$(curl -sSf "${AUTH[@]}" -H "Content-Type: application/json" -X POST "$API/deposit/depositions" -d '{}')
fi
ID=$(echo "$DEP" | json "d['id']"); BUCKET=$(echo "$DEP" | json "d['links']['bucket']")
HTML=$(echo "$DEP" | json "d['links'].get('html','')")
echo "Draft $ID. To resume later: export ZENODO_DEPOSITION_ID=$ID"

# 4. Upload; skip files already present with the same MD5; check Zenodo's MD5 of every upload.
EXISTING=$(curl -sSf "${AUTH[@]}" "$BUCKET" | json "'\n'.join(f\"{c['key']} {c['checksum']}\" for c in d.get('contents', []))")
for f in "${FILES[@]}"; do
  local_md5=$(md5 "$f")
  if grep -qx "$f md5:$local_md5" <<<"$EXISTING"; then echo "skip (already uploaded) $f"; continue; fi
  echo ">> uploading $f ($(du -h "$f" | cut -f1))"
  remote=$(curl -sSf --retry 3 "${AUTH[@]}" --upload-file "$f" "$BUCKET/$f" | json "d['checksum']")
  [ "$remote" = "md5:$local_md5" ] || { echo "CHECKSUM MISMATCH for $f: Zenodo $remote, local md5:$local_md5"; exit 1; }
  echo "   OK $remote"
done
echo
echo "ALL ${#FILES[@]} FILES UPLOADED AND CHECKSUM-VERIFIED into draft $ID (not published)."
echo "Next: open ${HTML:-the draft in Zenodo > Upload}, fill in the metadata (ZENODO_UPLOAD.md, step 3.3), and publish when the team agrees."
