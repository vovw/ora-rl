#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/rig_env.sh"
# Wait for the complete base suite before changing the verified OMEN server.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
d=outputs/spongebench-30-v1
py=envs/abc-sim/.venv/bin/python
omen=(ssh -o BatchMode=yes -o ConnectTimeout=8 -S "$HOME/.ssh/bart-omen.sock" "${ORA_SSH_HOST:?Set ORA_SSH_HOST in .real2sim.local or your environment}")
# Capture the parent launcher now. Refuse to signal a later, unrelated job.
server=$("${omen[@]}" 'pgrep -af "^bash /home/sra/ora-sponge/base-[[:alnum:]]+/serve_sponge_fp8.sh base$"')
[[ "$server" =~ ^[0-9]+\ bash\ /home/sra/ora-sponge/base-[[:alnum:]]+/serve_sponge_fp8.sh\ base$ ]]
echo "Waiting for 30 completed scenes from $server"
while tmux has-session -t '=spongebench-base' 2>/dev/null; do sleep 5; done
grep -qx 'Completed base' "$d/base.log"
"$py" -m scripts.real2sim.sponge_bench report
"$py" - <<'PY'
from scripts.real2sim.sponge_bench import OUT,manifest,client
import json
rows,_=manifest()
assert len(json.loads((OUT/'base/results.json').read_text()))==30
assert all((OUT/'base'/(r['id']+'.mp4')).is_file() for r in rows)
client.URL='http://127.0.0.1:18232'
assert client.request('/health')['requests']==0
PY
if pgrep -af '(^|/| )karma (rollout|infer)( |$)' ; then echo 'Karma active, refusing to switch'; exit 1; fi
"${omen[@]}" "bash -se -- '$server'" <<'REMOTE'
set -eu
cd /home/sra/ora-sponge/update6-efab23d5
sha256sum -c sha256sums
! tmux has-session -t '=sponge-u6' 2>/dev/null || exit 1
test "$(pgrep -af '^bash /home/sra/ora-sponge/base-[[:alnum:]]+/serve_sponge_fp8.sh base$')" = "$1"
pid=${1%% *}
kill -INT "$pid"
for i in {1..60}; do
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    sleep 1
done
if kill -0 "$pid" 2>/dev/null; then echo 'Base launcher did not exit'; exit 1; fi
tmux new-session -d -s sponge-u6 "bash start.sh >bench-start.log 2>&1"
REMOTE
for i in {1..240}; do
    if curl -fs --max-time 3 http://127.0.0.1:18202/health >/dev/null; then
        "${omen[@]}" 'grep -q "KARMA_READY.*update 6 efab23d5" ~/ora-sponge/update6-efab23d5/bench-start.log && tmux has-session -t "=sponge-u6"'
        "$py" -u -m scripts.real2sim.sponge_bench update6 >"$d/update6.log" 2>&1
        echo 'Completed both suites'
        exit 0
    fi
    sleep 3
done
echo 'Update 6 did not become ready'
exit 1
