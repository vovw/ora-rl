#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/rig_env.sh"
set -euo pipefail
cd "$(dirname "$0")/../.."
rl=$PWD
demo="$HOME/karma/demos/icl-segregation-20261220-064237/three-shot"
name=ora-icl-segregation-$(date +%Y%m%d-%H%M%S)
logs="$HOME/karma/logs/$name"
run="$HOME/karma/rollouts/$name"
mkdir "$logs"
if ! ss -lntH 'sport = :18222' | grep -q LISTEN; then
    ssh -S "$HOME/.ssh/ora4090-session" -fN -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -L 127.0.0.1:18222:127.0.0.1:18060 "${ORA_SSH_HOST:?Set ORA_SSH_HOST in .real2sim.local or your environment}"
fi
export PYTHONPATH="$rl/outputs/icl-deps:$HOME/Ora/serving/sglang:$rl:$HOME/kakad/ora"
cmd=("$rl/envs/abc-sim/.venv/bin/python" -u -m scripts.real2sim.segregation_icl "$demo" "$logs")
if [[ ${1:-} == --test ]]; then exec "${cmd[@]}" --test; fi
[[ $# == 0 ]] || exit 2
"${cmd[@]}" &
pid=$!
cleanup() { kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; }
trap cleanup EXIT
for i in {1..400}; do
    kill -0 "$pid" || { echo "See $logs/bridge.log"; exit 1; }
    [[ -s "$logs/port" ]] && break
    sleep .1
done
port=$(cat "$logs/port")
unset PYTHONPATH
cd "$HOME/karma"
trap ':' INT
echo "Three sorting examples per trial. Recording in $run"
uv run --no-sync karma rollout --rig yam_bimanual --ora-home \
  --interface left=can_left --interface right=can_right \
  --camera-serial top="${YAM_TOP_SERIAL:?Set YAM_TOP_SERIAL}" --camera-serial left_wrist="${YAM_LEFT_SERIAL:?Set YAM_LEFT_SERIAL}" \
  --camera-serial right_wrist="${YAM_RIGHT_SERIAL:?Set YAM_RIGHT_SERIAL}" --server "http://127.0.0.1:$port" \
  --request-timeout 15 --repo-id "local/$name" --root "$run" \
  --episodes 5 --episode-seconds 90 --fps 30 --chunk-size 5 --no-prefetch --speed 0.5 \
  --ora-demo-dir "$demo" --ora-first-demo 1 --ora-repeat-demo
