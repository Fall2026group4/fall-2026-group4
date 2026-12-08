#!/usr/bin/env bash
# Stage ONLY the model assets live inference needs and upload them to the private Modal volume
# "sae-faithfulness-demo-assets". Nothing else from the research artifacts or the Hugging Face cache is uploaded.
#
#   artifacts/results/openwebtext/convergence/layer_8/{relu,topk,jumprelu}_l0_128_uninterrupted_seed42/checkpoint_step_15000.pt
#       The three GPT-2 SAEs served by the demo (family owt_uninterrupted). They are part of the 512 checkpoints
#       cleared for public release. Each is checked against the SHA-256 in splice_lab/data/catalog.json.
#   hf/hub/models--gpt2                               snapshot 607a30d (refs/main), the files the backend reads
#   hf/hub/models--google--gemma-2-2b                 pinned revision c5ebcd4 (gated model, Gemma Terms of Use;
#                                                     kept in the private volume, not redistributed)
#   hf/hub/models--google--gemma-scope-2b-pt-res      only layer_12/width_16k/average_l0_82/params.npz at fd571b4
#
# Usage (from the repository root):  bash splice_lab/deploy/modal/stage_assets.sh [staging_dir]
# Requires: a Modal token (modal token new) and the populated local HF cache. Refuses to overwrite a staging dir.
set -euo pipefail
MODAL="${MODAL:-$HOME/sae-project/modal-venv/bin/modal}"
ARTIFACT_ROOT="${SPLICE_LAB_ARTIFACT_ROOT:-$HOME/sae-project/fall-2026-group4}"
HF="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
STAGE="${1:-$HOME/sae-project/modal-assets-staging}"
VOLUME=sae-faithfulness-demo-assets
[ -e "$STAGE" ] && { echo "refusing: $STAGE exists (remove it or pass another path)"; exit 1; }

python3 - "$ARTIFACT_ROOT" "$STAGE" <<'EOF'
import hashlib, json, shutil, sys
from pathlib import Path
root, stage = Path(sys.argv[1]), Path(sys.argv[2])
cat = {e['sae_id']: e for e in json.loads(Path('splice_lab/data/catalog.json').read_text())['entries']}
for arch in ('relu', 'topk', 'jumprelu'):
    e = cat[f'L8/base/{arch}/s42']
    assert e['registry_family'] == 'owt_uninterrupted', e        # cleared OpenWebText-only family
    src, dst = root / e['path'], stage / 'artifacts' / e['path']
    h = hashlib.sha256(src.read_bytes()).hexdigest()
    assert h == e['sha256'], f'{src}: {h} != catalog'
    dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
    print('SAE OK', e['path'])
EOF

copy_snapshot() {   # repo revision [only-file]
  local repo=$1 rev=$2 only=${3:-}
  local src="$HF/$repo/snapshots/$rev" dst="$STAGE/hf/hub/$repo"
  mkdir -p "$dst/snapshots/$rev" "$dst/refs"
  if [ -n "$only" ]; then mkdir -p "$dst/snapshots/$rev/$(dirname "$only")"; cp -L "$src/$only" "$dst/snapshots/$rev/$only"
  else cp -rL "$src/." "$dst/snapshots/$rev/"; fi
  [ -f "$HF/$repo/refs/main" ] && [ "$(cat "$HF/$repo/refs/main")" = "$rev" ] && echo -n "$rev" > "$dst/refs/main"
  echo "HF OK $repo@${rev:0:7} ${only:-(snapshot)}"
}
copy_snapshot models--gpt2 607a30d783dfa663caf39e06633721c8d4cfcd7e
copy_snapshot models--google--gemma-2-2b c5ebcd40d208330abc697524c919956e692655cf
copy_snapshot models--google--gemma-scope-2b-pt-res fd571b47c1c64851e9b1989792367b9babb4af63 \
  layer_12/width_16k/average_l0_82/params.npz

( cd "$STAGE" && find . -type f -print0 | sort -z | xargs -0 sha256sum > ../modal-assets-SHA256SUMS.txt )
echo "staged $(du -sh "$STAGE" | cut -f1) in $(find "$STAGE" -type f | wc -l) files; checksums: $(dirname "$STAGE")/modal-assets-SHA256SUMS.txt"

"$MODAL" volume create "$VOLUME" 2>/dev/null || true
"$MODAL" volume put "$VOLUME" "$STAGE/artifacts" /artifacts
"$MODAL" volume put "$VOLUME" "$STAGE/hf" /hf
"$MODAL" volume ls "$VOLUME" /
echo "uploaded to Modal volume $VOLUME"
