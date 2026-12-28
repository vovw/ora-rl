#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/rig_env.sh"
# Real YAMs. Only Karma reads the user's prompt and starts the motors.
set -euo pipefail
cd "$(dirname "$0")/../.."
rl=$PWD
py=$rl/envs/abc-sim/.venv/bin/python
deps="$rl/outputs/icl-deps:$HOME/Ora/serving/sglang:$rl:$HOME/kakad/ora"
export ORA_BASE_WS=ws://127.0.0.1:18227 ORA_ROOT="$HOME/Ora"
server=http://127.0.0.1:8213
task=red-box
prompt="Pick up the bottle and place it upright inside the red box. Release it gently and move the gripper away."
if [[ ${1:-} == --uncap-marker ]]; then
    shift
    task=uncap-marker
    prompt="Hold the marker body steady with one gripper. Grasp the cap with the other gripper and pull it straight off along the length of the marker. Stop pulling as soon as the cap comes free. Place the cap beside the uncapped marker on the table."
fi
run=ora-base-$task-$(date +%Y%m%d-%H%M%S)
args=(rollout --rig yam_bimanual --ora-home
    --interface left=can_left --interface right=can_right
    --camera-serial top="${YAM_TOP_SERIAL:?Set YAM_TOP_SERIAL}" --camera-serial left_wrist="${YAM_LEFT_SERIAL:?Set YAM_LEFT_SERIAL}"
    --camera-serial right_wrist="${YAM_RIGHT_SERIAL:?Set YAM_RIGHT_SERIAL}" --server "$server"
    --episodes 1 --episode-seconds 60 --fps 30 --speed 0.5 --chunk-size 5 --no-prefetch
    --repo-id "local/$run" --root "$HOME/karma/rollouts/$run")
[[ $# == 0 || ( $# == 1 && $1 == --check ) ]] || exit 2
ss -lntH 'sport = :18227' | grep -q LISTEN || { echo 'Start scripts/real2sim/serve_4090.sh first.'; exit 1; }
if ss -lntH 'sport = :8213' | grep -q LISTEN; then echo "Port 8213 busy"; exit 1; fi
PYTHONPATH="$deps" "$py" - <<'PY'
from scripts.real2sim.base_ws_bridge import BaseBridge,serve
from pathlib import Path
from urllib.request import urlopen
import json,threading,os
serials={p.read_text().strip() for p in Path('/sys/class/video4linux').glob('*/device/../serial')}
if not {os.environ['YAM_TOP_SERIAL'],os.environ['YAM_LEFT_SERIAL'],os.environ['YAM_RIGHT_SERIAL']} <= serials:raise SystemExit('Check YAM camera serials.')
for arm in ['left','right']:
 if not (int(Path('/sys/class/net/can_'+arm+'/flags').read_text(),16)&1):raise SystemExit('CAN link down')
b=BaseBridge()
try:
 with serve(b,"127.0.0.1",0) as http:
  threading.Thread(target=http.serve_forever,daemon=True).start()
  try:
   h=json.load(urlopen('http://127.0.0.1:%s/act'%http.server_port,timeout=4))
   assert (h['state_dim'],h['num_cameras'],h['horizon'],h['control_hz'])==(14,3,5,30)
  finally:http.shutdown()
finally:b.close()
print('Checked local bridge, camera IDs and CAN links.')
PY
if [[ ${1:-} == --check ]]; then
    cd "$HOME/karma"
    uv run --no-sync karma "${args[@]}" --help >/dev/null
    exit 0
fi
exec 8>outputs/.red-box.lock
flock -n 8 || exit 1
flag=$(mktemp)
bridge=
cleanup() {
    if [[ -n $bridge ]]; then kill "$bridge" 2>/dev/null || true; wait "$bridge" 2>/dev/null || true; fi
    exec 9>&-
    if [[ -s $flag ]]; then
        echo "Resuming the V6 simulation in tmux."
        tmux new-session -d -s "v6-resume-$$" -c "$rl" 'bash scripts/real2sim/eval210.sh --clearance-only >>outputs/tropicana210-v6.log 2>&1' 8>&-
    fi
    rm -f "$flag"
}
trap cleanup EXIT
exec 9>outputs/.bottle-sweep.lock
if ! flock -n 9; then
    "$py" -u - "$flag" <<'PY'
import json,os,signal,sys,time
from pathlib import Path
def running():
 for p in Path('/proc').glob('[0-9]*'):
  try:
   if (p/'cwd').resolve()==Path.cwd() and (p/'cmdline').read_bytes().endswith(b'\0-m\0scripts.real2sim.prompt210\0--clearance-only\0'):
    return int(p.name)
  except OSError:pass
pid=running()
if not pid:raise SystemExit("Another evaluation owns the 4090. No change made.")
def status():return json.loads(Path('outputs/tropicana50/prompts210-v6/summary.json').read_text())
start=status()['completed']
print('Waiting for V6 to finish its current episode. No hardware motion yet.')
while status()['completed']==start:
 if not Path(f'/proc/{pid}').exists():raise SystemExit('Check simulation server.')
 time.sleep(.1)
if status()['completed']<status()['total'] and running()==pid:
 os.kill(pid,signal.SIGINT)
 Path(sys.argv[1]).write_text('resume')
PY
    flock -w 20 9 || { echo 'Evaluation has not released the lock'; exit 1; }
fi
PYTHONPATH="$deps" "$py" -u -m scripts.real2sim.base_ws_bridge &
bridge=$!
for i in {1..120}; do
    kill -0 "$bridge" || exit 1
    if curl -fsS --max-time 2 "$server/act" >/dev/null 2>&1; then break; fi
    sleep .25
done
kill -0 "$bridge"
curl -fsS --max-time 4 "$server/act" | python3 -c 'import json,sys; d=json.load(sys.stdin);assert d["status"]=="ok" and d["video_icl"] is False and d["state_dim"]==14'
cd "$HOME/karma"
echo "Submitting the prompt powers and homes both arms. Clear their paths first."
echo "$prompt"
trap ':' INT
uv run --no-sync karma "${args[@]}"
