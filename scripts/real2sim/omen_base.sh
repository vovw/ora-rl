#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/rig_env.sh"
# Run from Yambox. This launches the server only, with a local tunnel.
set -euo pipefail
cd "$(dirname "$0")"
host="${ORA_SSH_HOST:?Set ORA_SSH_HOST in .real2sim.local or your environment}"
sock=$HOME/.ssh/ora4090-session
if ss -lntH 'sport = :8202' | grep -q LISTEN; then echo 'Yambox port 8202 already occupied'; exit 1; fi
if ! ssh -S "$sock" -O check "$host" 2>/dev/null; then
    ssh -M -S "$sock" -fN -o ControlPersist=7200 -o ServerAliveInterval=20 "$host"
fi
dir=$(ssh -S "$sock" "$host" 'mkdir -p ~/ora-bottles && mktemp -d ~/ora-bottles/base-XXXXXXXX')
[[ "$dir" =~ ^/home/sra/ora-bottles/base-[[:alnum:]]+$ ]]
scp -o ControlPath="$sock" serve_ora_base.sh omen_yam_bridge.py "$host:$dir/"
forward=127.0.0.1:8202:127.0.0.1:8202
ssh -S "$sock" -O forward -L "$forward" "$host"
trap 'ssh -S "$sock" -O cancel -L "$forward" "$host" 2>/dev/null || true' EXIT
ssh -tt -S "$sock" "$host" "bash '$dir/serve_ora_base.sh'"
