#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/rig_env.sh"
set -euo pipefail
host="${ORA_SSH_HOST:?Set ORA_SSH_HOST in .real2sim.local or your environment}"
sock="$HOME/.ssh/bart-omen.sock"
remote=(ssh -S "$sock" -o BatchMode=yes "$host")
engine=$("${remote[@]}" 'pgrep -af "^/home/sra/Ora/envs/sglang/.venv/bin/python -u -P /home/sra/ora-sponge/update6-efab23d5/omen_yam_bridge.py " | awk "{print \$6}"')
[[ $engine =~ ^/dev/shm/sponge6\.[[:alnum:]]+/engine\.sock$ ]]
if ! "${remote[@]}" "pgrep -af '^.*python -u -P $engine.trace.py $engine 18234 '"; then
    scp -o ControlPath="$sock" scripts/real2sim/omen_yam_bridge.py "$host:$engine.trace.py"
    "${remote[@]}" "cd ~/Ora && test -S $engine && tmux new-session -d -s sponge-trace 'PYTHONPATH=/home/sra/Ora/serving/sglang:/home/sra/Ora envs/sglang/.venv/bin/python -u -P $engine.trace.py $engine 18234 Update6 >$engine.trace.log 2>&1'"
fi
if ! ss -lntH 'sport = :18234' |grep -q LISTEN; then
    ssh -S "$sock" -O forward -L 127.0.0.1:18234:127.0.0.1:18234 "$host"
fi
for i in {1..30}; do
    if curl -sf http://127.0.0.1:18234/health | grep -q ora_text_trace; then exit 0; fi
    sleep 1
done
"${remote[@]}" "tail $engine.trace.log"
exit 1
