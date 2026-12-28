#!/usr/bin/env bash
# Fresh Update 6 only. Copy the frozen scenes and base reference, never old Update 6 data.
set -euo pipefail
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$PWD"
py=envs/abc-sim/.venv/bin/python
src="$PWD/outputs/spongebench-30-v1"
if [[ ${1:-} == --check ]]; then
    out=$(mktemp -d "$PWD/outputs/sb30-check-XXXXXXXX")
else
    if ! flock -n "$src/bench.lock" true || tmux has-session -t '=spongebench-u6' 2>/dev/null; then
        echo 'Benchmark already running.'; exit 1
    fi
    if pgrep -af '(^|/| )karma (rollout|infer)( |$)'; then echo 'Karma is active'; exit 1; fi
    if ss -lntH 'sport = :8090' | grep -q LISTEN; then echo 'Viewer port 8090 already in use'; exit 1; fi
    bash scripts/real2sim/sponge_u6_4090.sh
    out=$(mktemp -d "$PWD/outputs/spongebench-u6-$(date +%Y%m%d-%H%M%S)-XXXX")
fi
export SPONGEBENCH_OUT="$out" SPONGEBENCH_PORT=8090
echo "$out"
cp "$src"/{scenes.json,scenes.sha256} "$out/"
for name in base starts starts.zip; do ln -s "$src/$name" "$out/$name"; done
"$py" - <<'PY'
import json
from scripts.real2sim.sponge_bench import manifest,report,OUT,PROMPT
rows,digest=manifest()
assert json.loads((OUT/'base/config.json').read_text())['manifest_sha256']==digest
saved=report(OUT,rows)
assert len(saved['base'])==30 and not saved['update6'] and len(rows)==30
print('Update 6 starts at', rows[0]['id'],'seed',rows[0]['seed'],'with 30 new attempts')
print('Prompt:',PROMPT)
PY
if [[ ${1:-} == --check ]]; then exit 0; fi
for key in SPONGEBENCH_OUT SPONGEBENCH_PORT MUJOCO_GL PYOPENGL_PLATFORM PYTHONPATH; do
    opts+=(-e "$key=${!key}")
done
tmux new-session -d -s spongebench-u6-view "${opts[@]}" "$HOME/karma/.venv/bin/python scripts/real2sim/sponge_bench_view.py >'$out/viewer.log' 2>&1"
tmux new-session -d -s spongebench-u6-wb "${opts[@]}" "$HOME/.local/share/sponge-wb/bin/python -u scripts/real2sim/sponge_bench_wandb.py >'$out/wb.log' 2>&1"
tmux new-session -d -s spongebench-u6 "${opts[@]}" "$py -u -m scripts.real2sim.sponge_bench update6 >'$out/update6.log' 2>&1"
echo "Live viewer http://127.0.0.1:8090/"
echo "tail -f '$out/update6.log'"
