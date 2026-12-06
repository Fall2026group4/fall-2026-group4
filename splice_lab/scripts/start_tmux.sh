#!/usr/bin/env bash
# Start the Splice Lab backend and site in the tmux session `sae-demo` (windows: backend, frontend, logs).
# Idempotent: does nothing if the session already exists. Run at boot via crontab:
#   @reboot $HOME/sae-project/splice-lab/splice_lab/scripts/start_tmux.sh
# tmux sessions do not survive a reboot or an EC2 stop/start; without this the site is simply not running.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SESSION=sae-demo
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session $SESSION already running"; exit 0
fi
tmux new-session -d -s "$SESSION" -n backend -c "$ROOT"
tmux send-keys -t "$SESSION:backend" 'splice_lab/scripts/run_backend.sh' Enter
tmux new-window -t "$SESSION" -n frontend -c "$ROOT"
tmux send-keys -t "$SESSION:frontend" 'splice_lab/scripts/run_frontend.sh' Enter
tmux new-window -t "$SESSION" -n logs -c "$ROOT/splice_lab/logs"
echo "started tmux session $SESSION (backend 127.0.0.1:8000, site 127.0.0.1:5173)"
