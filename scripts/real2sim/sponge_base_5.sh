#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/rig_env.sh"
set -euo pipefail
cd "$HOME/karma"
server=http://127.0.0.1:18232
curl -fsS --max-time 5 "$server/health" | python3 -c 'import json,sys; h=json.load(sys.stdin); assert h["status"]=="ok" and (h["horizon"], h["control_hz"], h["action_temperature"],h["text_temperature"])==(5,30,0.6,0.1),h; print(h)'
run="spongerl-base-$(date +%Y%m%d-%H%M%S)"
echo "Saving to $HOME/karma/rollouts/$run"
echo "Prompt for each episode"
echo "pick up the sponge ball lift it up nicely then drop it in the box and make sure you use only 1 hand at a time and do not touch the box"
ORA_ROOT="$HOME/kakad/ora-rl" uv run karma rollout \
  --rig yam_bimanual --interface left=can_left --interface right=can_right \
  --camera-serial top="${YAM_TOP_SERIAL:?Set YAM_TOP_SERIAL}" --camera-serial left_wrist="${YAM_LEFT_SERIAL:?Set YAM_LEFT_SERIAL}" --camera-serial right_wrist="${YAM_RIGHT_SERIAL:?Set YAM_RIGHT_SERIAL}" \
  --server "$server" --ora-bottle-home --ora-720p \
  --episodes 5 --episode-seconds 60 --fps 30 --speed 1.0 \
  --chunk-size 5 --jpeg-quality 85 --no-prefetch \
  --repo-id "local/$run" --root "$HOME/karma/rollouts/$run"
