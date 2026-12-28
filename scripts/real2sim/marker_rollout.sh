#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/rig_env.sh"
# Interactive real hardware. Karma prompts for the task before power-up.
set -euo pipefail
cd "$HOME/karma"
export ORA_ROOT="$HOME/Ora"
run="ora-base-marker-$(date +%Y%m%d-%H%M%S)"
server=http://127.0.0.1:8202
curl -fsS --max-time 4 "$server/act" | python3 -c '
import sys,json
s=json.load(sys.stdin)
if (s.get("status"),s.get("state_dim"),s.get("num_cameras"),s.get("horizon"),s.get("control_hz"))!=("ok",14,3,5,30):
    sys.exit("Unexpected policy server")
'
echo "Suggested instruction"
echo "Put the marker fully inside the open pouch. Hold the pouch steady with one gripper and use the other to pull the zipper tab all the way closed. Release the pouch."
echo "Submitting the prompt powers the arms and starts homing. Clear the workspace first."
exec uv run --no-sync karma rollout --rig yam_bimanual \
    --interface left=can_left --interface right=can_right --ora-home \
    --server "$server" --episodes 1 --episode-seconds 60 --fps 30 \
    --speed 0.5 --chunk-size 5 --no-prefetch \
    --camera-serial top="${YAM_TOP_SERIAL:?Set YAM_TOP_SERIAL}" --camera-serial left_wrist="${YAM_LEFT_SERIAL:?Set YAM_LEFT_SERIAL}" \
    --camera-serial right_wrist="${YAM_RIGHT_SERIAL:?Set YAM_RIGHT_SERIAL}" \
    --repo-id "local/$run" --root "$HOME/karma/rollouts/$run"
