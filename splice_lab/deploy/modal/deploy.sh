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
if ! "$MODAL" secret list --json 2>/dev/null | python3 -c "import json,sys; sys.exit(0 if any((s.get('Name') or s.get('name')) == sys.argv[1] for s in json.load(sys.stdin)) else 1)" "$SECRET"; then
  umask 077; tmp=$(mktemp); trap 'rm -f "$tmp"' EXIT     # removed even if the next step fails
  python3 -c "import secrets; print('PROXY_SECRET=' + secrets.token_urlsafe(48))" > "$tmp"
  "$MODAL" secret create "$SECRET" --from-dotenv "$tmp" >/dev/null   # needs python-dotenv in the Modal venv
  rm -f "$tmp"; echo "created Modal secret $SECRET"
fi
if ! "$MODAL" secret list --json 2>/dev/null | python3 -c "import json,sys; sys.exit(0 if any((s.get('Name') or s.get('name')) == 'sae-faithfulness-demo-edge' for s in json.load(sys.stdin)) else 1)"; then
  MODAL="$MODAL" "$(dirname "$MODAL")/python" splice_lab/deploy/modal/create_edge_token.py
fi
"$MODAL" deploy splice_lab/deploy/modal/modal_app.py
