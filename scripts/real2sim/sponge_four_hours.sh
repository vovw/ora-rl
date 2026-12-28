#!/usr/bin/env bash
set -euo pipefail
dir=$(cd "$(dirname "$0")/../.." && pwd)
cd "$dir"
volume=/workspace/sponge-rl
source "$volume/a100/fast.sh"
cd "$dir"
for item in ora serving envs; do
    [[ -e "$item" ]] || ln -s "/opt/ora/$item" "$item"
done
# Older restored RunPod images store these scenes directly under /opt/ora.
mkdir -p ora_sim
for scene in ora_sponge_scene ora_uncap_scene; do
    [[ -d "ora_sim/$scene" ]] && continue
    src="/opt/ora/ora_sim/$scene"
    [[ -d "$src" ]] || src="/opt/ora/$scene"
    ln -s "$src" "ora_sim/$scene"
done
for item in /opt/ora/scripts/real2sim/*.py; do
    [[ -e scripts/real2sim/${item##*/} ]] || ln -s "$item" scripts/real2sim/
done
export PYTHONPATH="$dir:$PYTHONPATH"
export ORA_SPONGE_TIMED=1 ORA_SPONGE_LIVE=1
export ORA_SPONGE_STARTS="${ORA_SPONGE_STARTS:-$dir/ora_sim/ora_sponge_scene/training/scenes.json}"
export ORA_SPONGE_POOL="${ORA_SPONGE_POOL:-$dir/ora_sim/ora_sponge_scene/training/three-visible.json}"
if [[ ${1:-check} == check ]]; then
    CUDA_VISIBLE_DEVICES="" "$SGLANG_PYTHON" -m pytest -q modal_dev/tests/test_grpo.py modal_dev/tests/test_sponge_reward.py
    "$ABC_SIM_PYTHON" - <<'PY'
from scripts.real2sim.sponge_infer import *
rows=three_visible(Path(os.environ['ORA_SPONGE_STARTS']))
assert rows==json.loads(Path(os.environ['ORA_SPONGE_POOL']).read_text())
st=make(SimpleNamespace(seed=1,task=TASK))
try:
 for row in rows:
    st.reset(row['seed'], TASK)
    assert st.reward.timed and st.reward.step()['reward']==0
 assert st.views()[0].shape == (540,960,3)
 print("38 timed scenes and EGL verified")
finally: st.close()
PY
    exit 0
fi
[[ "$1" == start && -s "$SPONGE_BASE/config.json" && "$SPONGE_RUN" == /opt/sponge4h-* ]]
exec 9>/opt/sponge4h.lock
flock -n 9
[[ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0) -gt 72000 ]]
[[ $(df --output=avail -BG /opt | tail -1 | tr -dc 0-9) -ge 30 ]]
mkdir "$SPONGE_RUN"
mkdir "$volume/runs/${SPONGE_RUN##*/}"
cp "$dir/trainer.tar.gz" "$volume/runs/${SPONGE_RUN##*/}/"
bash "$volume/a100/restore-cache.sh"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits -l 5 > "$SPONGE_RUN/gpu.csv" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true' EXIT
set +e
timeout -k 15s 14400s "$SGLANG_PYTHON" -m scripts.real2sim.sponge_train start > "$SPONGE_RUN/train.log" 2>&1
rc=$?
echo "$rc" > "$SPONGE_RUN/exit"
"$SGLANG_PYTHON" -m scripts.real2sim.sponge_train archive
exit "$rc"
