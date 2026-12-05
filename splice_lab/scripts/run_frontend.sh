#!/usr/bin/env bash
# Serve the Splice Lab site on 127.0.0.1:5173 (Vite; proxies /v1 to the backend on 127.0.0.1:8000).
# Default: build once and serve the production bundle (`vite preview`). `--dev` runs the hot-reloading dev server instead.
set -euo pipefail
cd "$(dirname "$0")/../frontend"
export PATH="$HOME/.nvm/versions/node/v22.12.0/bin:$PATH"
mkdir -p ../logs
[ -d node_modules ] || npm ci --no-audit --no-fund
if [ "${1:-}" = "--dev" ]; then
  npx vite 2>&1 | tee -a ../logs/frontend.log
else
  npx tsc -b && npx vite build && npx vite preview 2>&1 | tee -a ../logs/frontend.log
fi
