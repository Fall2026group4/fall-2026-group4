#!/usr/bin/env bash
# Deploy (or redeploy) the public demo to Modal. Run from the repository root:
#   bash splice_lab/deploy/modal/deploy.sh
# Prerequisites:
# * `modal token new` done once;
# * assets uploaded by stage_assets.sh;
# * site built (npm run build in splice_lab/frontend).
# The proxy secret is generated once and never printed or written to the repository.
set -euo pipefail
MODAL="${MODAL:-$HOME/sae-project/modal-venv/bin/modal}"
SECRET=sae-faithfulness-demo-proxy
[ -f splice_lab/frontend/dist/index.html ] || { echo "build the site first: (cd splice_lab/frontend && npm run build)"; exit 1; }
"$MODAL" volume ls sae-faithfulness-demo-assets /artifacts >/dev/null 2>&1 || { echo "assets missing: run stage_assets.sh"; exit 1; }
if ! "$MODAL" secret list 2>/dev/null | grep -q "$SECRET"; then
  umask 077; tmp=$(mktemp)
  python3 -c "import secrets; print('PROXY_SECRET=' + secrets.token_urlsafe(48))" > "$tmp"
  "$MODAL" secret create "$SECRET" --from-dotenv "$tmp" >/dev/null
  rm -f "$tmp"; echo "created Modal secret $SECRET"
fi
"$MODAL" deploy splice_lab/deploy/modal/modal_app.py
