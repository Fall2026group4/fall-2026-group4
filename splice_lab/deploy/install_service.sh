#!/usr/bin/env bash
# Install and start the Splice Lab systemd service (run with sudo from anywhere). Re-running updates the unit.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
U="${SUDO_USER:-$(id -un)}"
H="$(getent passwd "$U" | cut -d: -f6)"
sed -e "s#@USER@#$U#g" -e "s#@REPO@#$REPO#g" -e "s#@HOME@#$H#g" "$REPO/splice_lab/deploy/splice-lab.service.in" \
  > /etc/systemd/system/splice-lab.service
systemctl daemon-reload
systemctl enable --now splice-lab.service
systemctl --no-pager status splice-lab.service | head -5
