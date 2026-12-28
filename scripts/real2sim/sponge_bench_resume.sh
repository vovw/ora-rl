#!/usr/bin/env bash
# Resume Update 6 only. Do not start a second policy client on this bridge.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=outputs/spongebench-30-v1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$PWD"
py=envs/abc-sim/.venv/bin/python
if tmux has-session -t '=spongebench-u6' 2>/dev/null || ! flock -n "$d/bench.lock" true; then
    echo 'A benchmark is already running.'; exit 1
fi
if pgrep -af '(^|/| )karma (rollout|infer)( |$)'; then echo 'Karma client active.'; exit 1; fi
"$py" - <<'PY'
import json
from scripts.real2sim.sponge_bench import manifest,OUT,MODELS,report
rows,digest=manifest()
for m in MODELS:
    cfg=json.loads((OUT/m/'config.json').read_text())
    assert cfg['manifest_sha256']==digest and cfg['expected_weight_sha256']==MODELS[m][1]
done=report(OUT,rows)
assert len(done['base'])==30
pending=[r['id'] for r in rows if r['id'] not in done['update6']]
if not pending:raise SystemExit('All trials completed')
print('Next scene',pending[0],'-',len(pending),'remaining')
PY
bash scripts/real2sim/sponge_u6_4090.sh
if ! tmux has-session -t '=spongebench-view' 2>/dev/null; then
    tmux new-session -d -s spongebench-view "$HOME/karma/.venv/bin/python scripts/real2sim/sponge_bench_view.py >>$d/viewer.log 2>&1"
fi
if ! tmux has-session -t '=spongebench-wb' 2>/dev/null; then
    tmux new-session -d -s spongebench-wb "$HOME/.local/share/sponge-wb/bin/python -u scripts/real2sim/sponge_bench_wandb.py >>$d/wb.log 2>&1"
fi
tmux new-session -d -s spongebench-u6 "export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH='$PWD'; $py -u -m scripts.real2sim.sponge_bench update6 >>$d/update6-resume.log 2>&1"
echo "View at http://127.0.0.1:8089/ and follow outputs/spongebench-30-v1/update6-resume.log"
