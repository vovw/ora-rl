#!/usr/bin/env bash
# Run on OMEN. Launch the official FP8 checkpoint with the YAM Box HTTP bridge.
set -euo pipefail
work=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/Ora"
py=$PWD/envs/sglang/.venv/bin/python
ckpt=$PWD/.cache/models/ora-fp8-main
if [[ ! -s "$ckpt/model.safetensors" ]]; then ckpt=$PWD/.cache/models/policy-fp8; fi
if ss -lntH 'sport = :8202' | grep -q LISTEN; then echo 'Port 8202 already occupied'; exit 1; fi
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if ((free < 17500)); then echo "GPU busy ($free MiB free)"; exit 1; fi
echo "Checking original Amazon-FAR/Ora-FP8 policy at $ckpt"
(cd "$ckpt" && echo '85912ff233e3101fd32b92c773e9b238399a8637ac2651e601d552ccfa9c077c  model.safetensors' | sha256sum -c -)
temp=$(mktemp -d /tmp/ora-base.XXXXXXXX)
cleanup() {
    for p in ${bridge:-} ${engine:-}; do
        kill -TERM -- "-$p" 2>/dev/null || true
        wait "$p" || true
    done
    rm -f "$temp/engine.sock"
    rmdir "$temp" || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
export ONE_MODEL_ROOT="$PWD" OMNI_ATTENTION_BACKEND=flashinfer PLAYGROUND_PRECISION=fp8
setsid bash serving/sglang/run.sh "$ckpt" 0 18060 --quantization fp8 --max-clients 1 --max-context-tokens 32768 --prefill-graph off --no-ws --backend-socket "$temp/engine.sock" >"$work/server.log" 2>&1 &
engine=$!
echo "Warming up. Log at $work/server.log"
until [[ -S "$temp/engine.sock" ]]; do
    if ! kill -0 "$engine" 2>/dev/null; then tail -20 "$work/server.log"; exit 1; fi
    sleep 1
done
PYTHONPATH="$PWD/serving/sglang:$PWD" setsid "$py" -P "$work/omen_yam_bridge.py" "$temp/engine.sock" 8202 "Ora base FP8" &
bridge=$!
wait -n "$engine" "$bridge"
