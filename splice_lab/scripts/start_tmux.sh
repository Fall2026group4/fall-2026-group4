#!/usr/bin/env bash
# Start the playground in the tmux session `sae-demo`: window `api` (models + FastAPI, 127.0.0.1:8000) and window `site`
# (Vite, 127.0.0.1:5173, proxies /api). Idempotent: does nothing if the session exists.
# To start it after every reboot, add to crontab:
#   @reboot $HOME/sae-project/splice-lab/splice_lab/scripts/start_tmux.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SESSION=sae-demo
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session $SESSION already running"; exit 0
fi
tmux new-session -d -s "$SESSION" -n api -c "$ROOT"
tmux send-keys -t "$SESSION:api" 'splice_lab/scripts/run_backend.sh' Enter
tmux new-window -t "$SESSION" -n site -c "$ROOT"
tmux send-keys -t "$SESSION:site" 'splice_lab/scripts/run_frontend.sh' Enter
echo "started tmux session $SESSION (site on 127.0.0.1:5173, API on 127.0.0.1:8000)"
