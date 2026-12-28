#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/rig_env.sh"
# Run on Yambox. Stop only the known SpongeRL U6 session and serve stock FP8.
set -euo pipefail
cd "$(dirname "$0")"
host="${ORA_SSH_HOST:?Set ORA_SSH_HOST in .real2sim.local or your environment}"
sock=$HOME/.ssh/bart-omen.sock
if pgrep -af '(^|/| )karma (rollout|infer)( |$)|sponge_infer[.]py |sponge-u6-match-.*/run[.]py ' ; then
    echo 'An inference client is active. Finish it before switching models.'
    exit 1
fi
if ss -lntH 'sport = :18232' | grep -q LISTEN; then echo 'Yambox port 18232 already occupied'; exit 1; fi
if ! ssh -S "$sock" -O check "$host" 2>/dev/null; then
    sock=$HOME/.ssh/ora-sponge-base-control
    if ! ssh -S "$sock" -O check "$host" 2>/dev/null; then
        ssh -M -S "$sock" -fN -o ControlPersist=7200 -o ServerAliveInterval=20 "$host"
    fi
fi
dir=$(ssh -S "$sock" "$host" 'mkdir -p ~/ora-sponge && mktemp -d ~/ora-sponge/base-XXXXXXXX')
[[ "$dir" =~ ^/home/sra/ora-sponge/base-[[:alnum:]]+$ ]]
scp -o ControlPath="$sock" serve_sponge_fp8.sh omen_yam_bridge.py "$host:$dir/"
forward=127.0.0.1:18232:127.0.0.1:18232
ssh -S "$sock" -O forward -L "$forward" "$host"
trap 'ssh -S "$sock" -O cancel -L "$forward" "$host" 2>/dev/null || true' EXIT
ssh -S "$sock" "$host" 'bash -se' <<'REMOTE'
set -eu
test -s "$HOME/Ora/.cache/models/ora-fp8-main/model.safetensors"
if ss -lntH "sport = :18232" | grep -q LISTEN; then echo "OMEN bridge port occupied"; exit 1; fi
if tmux has-session -t '=sponge-u6' 2>/dev/null; then
    pane=$(tmux display-message -p -t '=sponge-u6:' '#{pane_current_path}')
    [[ "$pane" == "$HOME/ora-sponge/update6-efab23d5" ]]
    echo 'Stopping SpongeRL update 6'
    tmux send-keys -t '=sponge-u6:' C-c
fi
for i in {1..60}; do
    if ! tmux has-session -t '=sponge-u6' 2>/dev/null && (( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) > 20000 )); then exit 0; fi
    sleep 1
done
echo 'GPU still busy. No other jobs were stopped.'
exit 1
REMOTE
echo 'Starting base Ora FP8, 65536 context. Wait for KARMA_READY and keep this terminal open.'
ssh -tt -S "$sock" "$host" "bash '$dir/serve_sponge_fp8.sh' base"
