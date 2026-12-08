#!/usr/bin/env bash
# Public mode: the API also serves the built site (frontend/dist) with rate limits and security headers, on 127.0.0.1 only.
# Run by the systemd unit splice_lab/deploy/splice-lab.service; the public HTTPS link is Tailscale Funnel -> 127.0.0.1:8000.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f splice_lab/.env ] && source splice_lab/.env
: "${SPLICE_LAB_VENV:=$HOME/sae-project/splice-lab-venv}"
[ -f splice_lab/frontend/dist/index.html ] || { echo 'splice_lab/frontend/dist missing: run npm run build in splice_lab/frontend' >&2; exit 1; }
export SPLICE_LAB_ARTIFACT_ROOT HF_HUB_OFFLINE=1 SPLICE_LAB_PUBLIC=1
exec "$SPLICE_LAB_VENV/bin/python" -m uvicorn splice_lab.backend.server:app --host 127.0.0.1 \
  --port "${SPLICE_LAB_BACKEND_PORT:-8000}" --no-server-header --timeout-keep-alive 30 --limit-concurrency 64
