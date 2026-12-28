#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/rig_env.sh"
# Run on Yambox. The only interactive input is SSH authentication, if needed.
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:-}
[[ -z "$mode" || "$mode" == --suite || "$mode" == --prompt-suite ]] || { echo "Usage: $0 [--suite|--prompt-suite]"; exit 2; }
prior=${2:-}
if [[ -n "$prior" && ( "$mode" != --prompt-suite || ! "$prior" =~ ^sim-[[:alnum:]]{8}$ ) ]]; then
    echo "Usage: $0 --prompt-suite [sim-XXXXXXXX]"
    exit 2
fi
host="${ORA_SSH_HOST:?Set ORA_SSH_HOST in .real2sim.local or your environment}"
sock="$HOME/.ssh/ora4090-session"
if ! ssh -S "$sock" -O check "$host" 2>/dev/null; then
    sock=$(mktemp -d)/control
    ssh -M -S "$sock" -fN -o ServerAliveInterval=20 -o ControlPersist=600 "$host"
    trap 'ssh -S "$sock" -O exit "$host" 2>/dev/null || true; rmdir "$(dirname "$sock")" || true' EXIT
fi
remote() { ssh -S "$sock" -o BatchMode=yes "$host" "$@"; }
bash scripts/real2sim/rtx_bundle.sh
path=$(remote 'mkdir -p "$HOME/ora-bottles" && mktemp -d "$HOME/ora-bottles/sim-XXXXXXXX"')
[[ "$path" =~ ^/[a-zA-Z0-9_./-]+/ora-bottles/sim-[[:alnum:]]+$ ]] || exit 1
echo "Installing in $path"
remote "tar -xzf - -C '$path'" < outputs/home-fit/ora-4090.tar.gz
remote "cd '$path' && nvidia-smi --query-gpu=name,memory.free --format=csv && bash scripts/real2sim/rtx_run.sh $mode $prior"
out="outputs/home-fit/episode1/${path##*/}"
mkdir -p "$out"
base="http://localhost:8676/episode1/${path##*/}"
if [[ -n "$mode" ]]; then
    remote "cd '$path' && tar -cf - run-*/suite.json run-*/ep-*/trace.npz run-*/ep-*/result.json" | tar -xf - --strip-components=1 -C "$out"
    cat "$out/suite.json"
    echo
    for ep in "$out"/ep-*; do
        envs/abc-sim/.venv/bin/python -m scripts.real2sim.ora_video "$ep"
        echo "$base/${ep##*/}/ora.mp4"
    done
    python3 scripts/real2sim/suite_viewer.py "$out"
    echo "$base/"
else
    remote "cd '$path' && tar -cf - run-*/trace.npz run-*/result.json" | tar -xf - --strip-components=1 -C "$out"
    envs/abc-sim/.venv/bin/python -m scripts.real2sim.ora_video "$out"
    echo "$base/ora.mp4"
fi
