#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/rig_env.sh"
# Run Update 6 first on its verified bridge, then switch that bridge only to stock FP8.
set -euo pipefail
cd "$(dirname "$0")/../.."
export SPONGEBENCH_PHYSICS=v2-fixed
export SPONGEBENCH_TRACE=1
export SPONGEBENCH_OUT="$PWD/outputs/traced/spongebench-30-$SPONGEBENCH_PHYSICS"
export PYTHONPATH="$PWD" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
d="$SPONGEBENCH_OUT"
py=envs/abc-sim/.venv/bin/python
bench=("$py" -u -m scripts.real2sim.sponge_bench)
socket=$HOME/.ssh/bart-omen.sock
host="${ORA_SSH_HOST:?Set ORA_SSH_HOST in .real2sim.local or your environment}"
omen=(ssh -o BatchMode=yes -S "$socket" "$host")
mkdir -p "$d" outputs/spongebench-30-v1
exec 9>"$d/suite.lock"
flock -n 9
idle() {
    if pgrep -af '(^|/| )karma (rollout|infer)( |$)'; then exit 1; fi
    flock -n outputs/spongebench-30-v1/bench.lock true
}
idle
if [[ ! -f "$d/starts.zip" ]]; then "${bench[@]}" build; fi
"${bench[@]}" report
bash scripts/real2sim/sponge_u6_4090.sh
curl -fsS -X POST -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:18202/reset
bash scripts/real2sim/sponge_trace_bridge.sh
parent=$("${omen[@]}" 'pgrep -fx "bash start.sh" | while read -r pid; do if [[ $(readlink "/proc/$pid/cwd") == "$HOME/Ora" ]]; then echo "$pid"; fi; done')
[[ "$parent" =~ ^[0-9]+$ ]]
"${bench[@]}" update6 >>"$d/update6.log" 2>&1
idle
"$py" - <<'PY'
from scripts.real2sim.sponge_bench import OUT,report,manifest,client
assert len(report(OUT,manifest()[0])['update6'])==30
assert client.request('/health')['requests']==0
client.URL='http://127.0.0.1:18234'
assert client.request('/health')['requests']==0
PY
if ss -lntH 'sport = :18232'|grep -q LISTEN; then exit 1; fi
dir=$("${omen[@]}" 'mktemp -d ~/ora-sponge/base-XXXXXXXX')
[[ "$dir" =~ ^/home/sra/ora-sponge/base-[[:alnum:]]+$ ]]
scp -o BatchMode=yes -o ControlPath="$socket" scripts/real2sim/{serve_sponge_fp8.sh,omen_yam_bridge.py} "$host:$dir/"
"${omen[@]}" "bash -se -- $parent $dir" <<'REMOTE'
set -eu
test "$(readlink "/proc/$1/cwd")" = "$HOME/Ora"
test "$(ps -p "$1" -o args=)" = 'bash start.sh'
pgrep -P "$1" -af 'omen_yam_bridge.py .*sponge6\..*8202 SpongeRL update 6 efab23d5'
test -s "$HOME/Ora/.cache/models/ora-fp8-main/model.safetensors"
tmux kill-session -t '=sponge-trace'
kill -TERM "$1"
for i in {1..90}; do
    if ! kill -0 "$1" 2>/dev/null && (( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) > 20000 )); then
        tmux new-session -d -s sponge-v2-base "bash $2/serve_sponge_fp8.sh base >$2/run.log 2>&1"
        exit 0
    fi
    sleep 1
done
exit 1
REMOTE
ssh -S "$socket" -O forward -L 127.0.0.1:18232:127.0.0.1:18232 "$host"
for i in {1..240}; do
    if curl -fs --max-time 3 http://127.0.0.1:18232/health; then
        "${omen[@]}" "tmux has-session -t '=sponge-v2-base' && grep -q KARMA_READY '$dir/run.log'"
        "${bench[@]}" base >>"$d/base.log" 2>&1
        "$py" -u -m scripts.real2sim.sponge_bench_replay_check >"$d/replay.log"
        exit 0
    fi
    sleep 3
done
exit 1
