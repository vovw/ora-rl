#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/rig_env.sh"
# Copy inference weights only, merge on OMEN, run one offline 30s simulated episode.
set -euo pipefail
cd "$(dirname "$0")/../.."
host="${ORA_SSH_HOST:?Set ORA_SSH_HOST in .real2sim.local or your environment}"
model=${1:-outputs/hf-yam-dcPKkk/model}
sock="$HOME/.ssh/ora4090-session"
if ! ssh -S "$sock" -O check "$host" 2>/dev/null; then
    sock=$(mktemp -d)/control
    ssh -M -S "$sock" -fN -o ServerAliveInterval=20 -o ControlPersist=1800 "$host"
    trap 'ssh -S "$sock" -O exit "$host" 2>/dev/null || true; rmdir "$(dirname "$sock")" || true' EXIT
fi
remote() { ssh -S "$sock" -o BatchMode=yes "$host" "$@"; }
path=$(remote 'mkdir -p ~/ora-bottles && mktemp -d ~/ora-bottles/sim-XXXXXXXX')
[[ "$path" =~ ^/home/sra/ora-bottles/sim-[a-zA-Z0-9]+$ ]]
echo "$path"
remote "cd '$path' && mkdir adapter && nvidia-smi --query-gpu=name,memory.free --format=csv && df -h ."
bash scripts/real2sim/rtx_bundle.sh
scp -o ControlPath="$sock" "$model"/adapter_{config.json,model.safetensors} "$host:$path/adapter/"
scp -o ControlPath="$sock" scripts/real2sim/merge_yam.py outputs/home-fit/ora-4090.tar.gz "$host:$path/"
hash=$(sha256sum "$model/adapter_model.safetensors" | cut -d' ' -f1)
remote "cd '$path' && echo '$hash  adapter/adapter_model.safetensors' | sha256sum -c - && tar xzf ora-4090.tar.gz && ~/Ora/envs/sglang/.venv/bin/python -u merge_yam.py ~/Ora adapter merged && ORA_WS= ORA_CHUNKS=180 ORA_MERGED_CKPT='$path/merged' bash scripts/real2sim/rtx_run.sh"
out="outputs/home-fit/episode1/${path##*/}"
mkdir -p "$out"
remote "cd '$path' && tar -cf - run-*/trace.npz run-*/result.json" | tar -xf - --strip-components=1 -C "$out"
cp "$model/adapter_config.json" "$out/"
echo "$hash" > "$out/adapter.sha256"
envs/abc-sim/.venv/bin/python -m scripts.real2sim.ora_video "$out"
echo "http://localhost:8676/episode1/${path##*/}/ora.mp4"
