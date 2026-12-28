#!/usr/bin/env bash
# OMEN only. Run from the directory containing the verified Batch 23 adapter.
set -euo pipefail
cd "$(dirname "$0")"
work=$PWD
ora=$HOME/Ora
py=$ora/envs/sglang/.venv/bin/python
echo '7eb36bc8681a79119d42e78277e1e223f1b5d87eb19e26bf341c57a34cab4ed1  adapter/adapter_model.safetensors' | sha256sum -c -
if ss -lntH 'sport = :8202' | grep -q LISTEN; then echo '8202 already occupied'; exit 1; fi
(( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) > 20000 )) || { echo 'GPU busy'; exit 1; }
(( $(df -B1 --output=avail /dev/shm|tail -1) > 20000000000 && $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 32000000 )) || { echo 'Insufficient free RAM for temporary merge'; exit 1; }
temp=$(mktemp -d /dev/shm/ora23.XXXXXXXX)
cleanup() {
    if [[ -n ${pid:-} ]]; then kill -TERM -- "-$pid" 2>/dev/null || true; wait "$pid" || true; fi
    rm -rf -- "$temp"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
"$py" -u - "$temp" <<'PY'
from merge_yam import merge
import sys,json
from pathlib import Path
src=Path.home()/".cache/huggingface/hub/models--Amazon-FAR--Ora-BF16/snapshots/88b958391af7f29bcbbd166727d104d45391b713"
assert (src/"model.safetensors").stat().st_size==18882890968
cfg=json.loads(Path("adapter/adapter_config.json").read_text())
assert cfg["r"]==16 and cfg["lora_alpha"]==32 and cfg["revision"]==src.name
merge(src,Path("adapter"),Path(sys.argv[1])/"merged","cuda")
PY
cd "$ora"
export ONE_MODEL_ROOT="$ora" OMNI_ATTENTION_BACKEND=flashinfer
setsid bash serving/sglang/run.sh "$temp/merged" 0 18060 --quantization fp8 --max-clients 1 --max-context-tokens 32768 --prefill-graph off --no-ws --backend-socket "$temp/engine.sock" >"$work/karma-server.log" 2>&1 &
pid=$!
echo "Warming up. Log at $work/karma-server.log"
until [[ -S "$temp/engine.sock" ]]; do
    if ! kill -0 "$pid" 2>/dev/null; then tail -20 "$work/karma-server.log"; exit 1; fi
    sleep 1
done
PYTHONPATH="$ora/serving/sglang:$ora" "$py" -P "$work/omen_yam_bridge.py" "$temp/engine.sock" 8202
