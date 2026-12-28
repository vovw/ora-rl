#!/usr/bin/env bash
# Run on the GPU host in the extracted simulation folder. No hardware or public listeners.
set -euo pipefail
cd "$(dirname "$0")/../.."
sim=$PWD
ora=${ORA_ROOT:-"$HOME/Ora"}
export PATH="$HOME/.local/bin:$PATH"
py="$ora/envs/abc-sim/.venv/bin/python"
if ! "$py" -c 'import cv2,daqp,mink,mujoco,msgpack,websockets;assert mujoco.__version__=="4.0.1"' 2>/dev/null; then
    py="$sim/.venv/bin/python"
    if [[ ! -x "$py" ]]; then uv venv --python 3.12 "$sim/.venv"; fi
    uv pip install --python "$py" mujoco==4.0.1 numpy==2.5.2 mink==1.3.0 daqp==0.12.0 scipy==1.18.0 pillow websockets msgpack opencv-python-headless
fi
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1
"$py" -m scripts.real2sim.ora_eval --test --chunks 2 --out smoke
if [[ ${1:-} == --test ]]; then exit 0; fi
context=32768
episodes=1
chunks=${ORA_CHUNKS:-24}
extra=()
if [[ ${1:-} == --prompt-suite ]]; then
    episodes=5
    chunks=270
    extra+=(--prompt-suite)
elif [[ ${1:-} == --suite ]]; then
    # SglangServingCfg adds seven engine slots to the requested session length.
    context=$((262144 - 7))
    episodes=5
    chunks=270
fi
echo "$episodes episode(s), $chunks chunks each, context limit $context"
out=$(mktemp -d "$sim/run-XXXXXXXX")
echo "Run directory $out"
if [[ ${1:-} == --prompt-suite && -n ${2:-} ]]; then
    [[ "$2" =~ ^sim-[[:alnum:]]{8}$ ]] || exit 2
    previous=("$HOME/ora-bottles/$2"/run-*)
    [[ ${#previous[@]} == 1 && -d "${previous[0]}" ]] || { echo "Cannot identify prior run in $2"; exit 1; }
    for ep in "${previous[0]}"/ep-0[1-5]; do
        [[ -s "$ep/result.json" && -s "$ep/trace.npz" ]] || continue
        mkdir "$out/${ep##*/}"
        cp "$ep/result.json" "$ep/trace.npz" "$out/${ep##*/}/"
    done
    extra+=(--resume)
fi
if [[ -z ${ORA_WS:-} ]]; then
    ckpt=${ORA_MERGED_CKPT:-}
    if [[ -n "$ckpt" ]]; then
        [[ -s "$ckpt/model.safetensors" && -s "$ckpt/config.json" ]] || exit 1
        extra+=(--prompt "Stand both bottles upright in the cardboard box, one at a time.")
    else
        for dir in "$ora"/.cache/models/{ora-fp8-main,policy-fp8}; do
            if [[ -s "$dir/config.json" ]] && compgen -G "$dir/*.safetensors" >/dev/null; then ckpt=$dir; break; fi
        done
        [[ -n "$ckpt" ]] || { echo "No FP8 base checkpoint in $ora/.cache/models"; exit 1; }
    fi
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
    if ((free<17500)); then echo "GPU has only $free MiB free. Check for an existing Ora service."; exit 1; fi
    port=$("$py" -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
    export ORA_WS=ws://127.0.0.1:$port
    echo "Launching local policy with FP8 serving from $ckpt"
    (cd "$ora" && export OMNI_ATTENTION_BACKEND=flashinfer ONE_MODEL_ROOT="$ora" &&
        exec setsid bash serving/sglang/run.sh "$ckpt" 0 "$port" --quantization fp8 --max-clients 1 \
            --max-context-tokens "$context" --prefill-graph off) >"$out/server.log" 2>&1 &
    pid=$!
    cleanup() { kill -TERM -- "-$pid" 2>/dev/null || true; wait "$pid" || true; }
    trap cleanup EXIT
    for ((i=0;i<480;i++)); do
        if ! kill -0 "$pid" 2>/dev/null; then tail -35 "$out/server.log"; exit 1; fi
        if ss -lntH "sport = :$port" | grep -q LISTEN; then break; fi
        sleep 1
    done
fi
"$py" -u -m scripts.real2sim.ora_eval --url "$ORA_WS" "${extra[@]}" --episodes "$episodes" --chunks "$chunks" --out "$out"
