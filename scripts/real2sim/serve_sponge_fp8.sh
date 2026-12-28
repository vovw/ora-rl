#!/usr/bin/env bash
# OMEN. Launch an isolated simulation-only server from a fresh copy of the official weights.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ora="$HOME/Ora"
py="$ora/envs/sglang/.venv/bin/python"
port=18232
if ss -lntH "sport = :$port" | grep -q LISTEN; then echo "Bridge port busy"; exit 1; fi
(( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) > 20000 )) || { echo 'GPU busy'; exit 1; }
tmp=$(mktemp -d /dev/shm/sponge-fp8.XXXXXXXX)
cleanup() {
    for pid in ${bridge:-} ${engine:-}; do
        kill -TERM -- "-$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    rm -rf -- "$tmp"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
if [[ "$1" == base ]]; then
    ckpt="$ora/.cache/models/ora-fp8-main"
    (cd "$ckpt" && echo '85912ff233e3101fd32b92c773e9b238399a8637ac2651e601d552ccfa9c077c  model.safetensors' | sha256sum -c -)
    label="Sponge · base FP8"
else
    (( $(df -B1 --output=avail /dev/shm|tail -1) > 20000000000 )) || { echo 'Insufficient shared RAM'; exit 1; }
    adapter=$(realpath "$1")
    test -s "$adapter/adapter_model.safetensors"
    ckpt="$tmp/merged"
    HF_HUB_OFFLINE=1 "$py" "$here/merge_yam.py" "$ora" "$adapter" "$ckpt"
    label="Sponge · GRPO FP8"
fi
cd "$ora"
export ONE_MODEL_ROOT="$ora" OMNI_ATTENTION_BACKEND=flashinfer
setsid bash serving/sglang/run.sh "$ckpt" 0 18233 --quantization fp8 --max-clients 1 --max-context-tokens 65536 \
  --prefill-graph off --no-ws --backend-socket "$tmp/engine.sock" >"$here/sponge-server.log" 2>&1 &
engine=$!
until [[ -S "$tmp/engine.sock" ]]; do
    if ! kill -0 "$engine" 2>/dev/null; then tail -25 "$here/sponge-server.log"; exit 1; fi
    sleep 1
done
PYTHONPATH="$ora/serving/sglang:$ora" setsid "$py" -P "$here/omen_yam_bridge.py" "$tmp/engine.sock" "$port" "$label" &
bridge=$!
wait -n "$engine" "$bridge"
