#!/usr/bin/env bash
# Run from the unpacked overlay. Default check is CPU-only.
set -euo pipefail
mode=${1:-check}
case "$mode" in check|resume-one) ;; *) echo "Use check or resume-one"; exit 2;; esac
volume=/workspace/sponge-rl
root=$(cd "$(dirname "$0")/../.." && pwd)
[[ "$root" != /opt/ora && -f "$root/modal_dev/rl/grpo.py" ]]
if [[ ! -f /dev/shm/ora-base/config.json || ! -x /opt/ora/envs/sglang/.venv/bin/python ]]; then
    echo "Restore the saved project first with bash $volume/restore.sh"
    exit 1
fi
if [[ "$mode" == check ]]; then export CUDA_VISIBLE_DEVICES=""; fi
source "$volume/a100/fast.sh"
cd "$root"
for item in ora serving envs outputs; do
    if [[ ! -e "$item" ]]; then ln -s "/opt/ora/$item" "$item"; fi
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
    if [[ ! -e scripts/real2sim/${item##*/} ]]; then ln -s "$item" scripts/real2sim/; fi
done
export PYTHONPATH="$root:$PYTHONPATH"
export SOURCE_RUN="$volume/runs/smoke-20261226T090415Z"
DEST_RUN=$(mktemp -d /opt/sponge64-XXXXXXXX)
export DEST_RUN
if [[ "$mode" == check ]]; then trap 'rm -rf -- "$DEST_RUN"' EXIT; fi
"$SGLANG_PYTHON" - <<'PY'
from pathlib import Path
import hashlib, json, os, shutil
import torch, causal_conv1d, causal_conv1d_cuda
from modal_dev.rl import grpo, train, rollout
from ora.rl.rollout.sglang_serving import SglangServingCfg, _ENGINE_CONTEXT_HEADROOM
assert Path(grpo.__file__).resolve().is_relative_to(Path.cwd())
assert Path(os.environ['ORA_SPONGE_STARTS']).is_file()
cfg = SglangServingCfg(max_context_tokens=65536, max_total_tokens=4*(65536+_ENGINE_CONTEXT_HEADROOM),
                        max_running_requests=4, mem_fraction_static=0.70, attention_backend="flashinfer")
print("Per-session context", cfg.max_context_tokens, "pool", cfg.max_total_tokens)
src = Path(os.environ['SOURCE_RUN'])
dst = Path(os.environ['DEST_RUN'])
manifest = json.loads((src/'manifest.json').read_text())
for name in ('adapter_model.safetensors','optimizer.pt','adapter_config.json','grpo_config.json'):
    rel = Path('iter-0000/adapter') / name
    (dst/rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src/'results'/rel, dst/rel)
    with (dst/rel).open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != manifest[f'results/{rel}']:
            raise RuntimeError(f'Failed checksum for {name}')
print('Verified smoke LoRA and optimizer')
PY
if [[ "$mode" == check ]]; then
    "$ABC_SIM_PYTHON" -c "from ora.playground.stations.yam_sponge import SpongeStation; print(SpongeStation.name)"
    "$SGLANG_PYTHON" -m pytest -q modal_dev/tests/test_grpo.py
    exit 0
fi
bash "$volume/a100/restore-cache.sh"
run=${DEST_RUN##*/}
"$SGLANG_PYTHON" -m modal_dev.rl.train --task yam_sponge --run-name "$run" \
    --iters 2 --resume --seeds 0 --seed-stride 1 --group-size 4 --num-stations 4 \
    --max-chunks 360 --max-context-tokens 65536 --mem-fraction 0.70 --reward-mode raw \
    --no-wandb --base-checkpoint /dev/shm/ora-base --output-root /opt \
    --tmp-dir /opt/ora-batches --active-ckpt-dir /dev/shm/ora-active 2>&1 | tee "$DEST_RUN/train.log"
mkdir -p "$volume/runs/$run"
tar -C "$DEST_RUN" -cf "$volume/runs/$run/results.tar" iter-0001 metrics.jsonl train.log
(cd "$volume/runs/$run" && sha256sum results.tar > results.sha256)
echo "Saved $volume/runs/$run"
