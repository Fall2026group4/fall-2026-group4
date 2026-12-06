#!/usr/bin/env bash
# Start the playground API (FastAPI/Uvicorn, 127.0.0.1:8000) in the foreground; meant to run inside tmux (see splice_lab/README.md).
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f splice_lab/.env ] && source splice_lab/.env
: "${SPLICE_LAB_VENV:=$HOME/sae-project/splice-lab-venv}"
export SPLICE_LAB_ARTIFACT_ROOT HF_HUB_OFFLINE=1
mkdir -p splice_lab/logs
"$SPLICE_LAB_VENV/bin/python" -m uvicorn splice_lab.backend.server:app --host 127.0.0.1 \
  --port "${SPLICE_LAB_BACKEND_PORT:-8000}" 2>&1 | tee -a splice_lab/logs/backend.log
