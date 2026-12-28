#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/rig_env.sh"
# Launch or reconnect to the verified SpongeRL deployment from Yambox.
set -euo pipefail
cd "$(dirname "$0")/../.."
host="${ORA_SSH_HOST:?Set ORA_SSH_HOST in .real2sim.local or your environment}"
socket="$HOME/.ssh/bart-omen.sock"
if ! ssh -S "$socket" -O check "$host" 2>/dev/null; then
    ssh -M -S "$socket" -fN -o ControlPersist=4h -o ServerAliveInterval=20 "$host"
fi
remote=(ssh -o BatchMode=yes -S "$socket" "$host")
"${remote[@]}" 'bash -se' <<'REMOTE'
set -euo pipefail
cd "$HOME/ora-sponge/update6-efab23d5"
echo "efab23d5506798c0cded5b6f93534ba39e0f659d6c6eae24421237ba5940e473  adapter/adapter_model.safetensors" | sha256sum -c -
sha256sum -c sha256sums
if ! tmux has-session -t '=sponge-u6' 2>/dev/null; then
    if ss -lntH 'sport = :8202 or sport = :18060' | grep -q LISTEN || nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader |grep -q '[0-9]'; then
        echo 'GPU or bridge occupied. Existing services left alone.'
        nvidia-smi
        exit 1
    fi
    echo "Starting Update 6. Allow a few minutes for the BF16 merge and FP8 warmup."
    tmux new-session -d -s sponge-u6 "bash start.sh >resume-start.log 2>&1"
else
    echo "Checking existing sponge-u6 deployment."
fi
for i in {1..180}; do
    if ! tmux has-session -t '=sponge-u6' 2>/dev/null; then
        tail -12 resume-start.log server.log
        exit 1
    fi
    if curl -fs --max-time 4 http://127.0.0.1:8202/health >/dev/null; then break; fi
    sleep 3
done
python3 - <<'PY'
import json,subprocess,urllib.request,re
from pathlib import Path
def require(ok,why):
    if not ok: raise SystemExit(why)
s=subprocess.check_output(['ss','-lntpH','sport = :8202'],text=True)
match=re.search(r'pid=(\d+)',s)
require(match,'No listener on 8202')
proc=Path('/proc')/match.group(1)
def cmd(p):return (p/'cmdline').read_bytes().decode().strip('\0').split('\0')
bridge=cmd(proc)
require(str(Path.cwd()/'omen_yam_bridge.py') in bridge and 'update 6 efab23d5' in bridge[-1],'Wrong model bridge')
sock=Path(bridge[-3])
require(sock.parent.name.startswith('sponge6.') and sock.is_socket(),'Unexpected backend socket')
parent=(proc/'stat').read_text().split()[3]
children=Path(f'/proc/{parent}/task/{parent}/children').read_text().split()
engine=next((args for pid in children if '--backend-socket' in (args:=cmd(Path('/proc')/pid)) and str(sock) in args),None)
require(engine,'No matching engine')
for key,val in {'--checkpoint':str(sock.parent/'merged'),'--quantization':'fp8','--max-context-tokens':'65536'}.items():
    require(key in engine and engine[engine.index(key)+1]==val,'Wrong '+key)
require(json.load(urllib.request.urlopen('http://127.0.0.1:8202/health',timeout=5))['status']=='ok','Unhealthy bridge')
print('Verified Update 6, FP8, 65,536 tokens',sock)
PY
REMOTE
if ss -lntH 'sport = :18202'|grep -q LISTEN; then
    pid=$(ssh -S "$socket" -O check "$host" 2>&1 |sed -n 's/.*pid=\([0-9]*\).*/\1/p')
    if [[ -z "$pid" ]] || ! ss -lntpH 'sport = :18202'|grep -q "pid=$pid,"; then
        echo 'Another process owns 18202. No change made.'; exit 1
    fi
else
    ssh -S "$socket" -O forward -L 127.0.0.1:18202:127.0.0.1:8202 "$host"
fi
curl -fsS --max-time 5 http://127.0.0.1:18202/health
echo
echo "READY on Yambox port 18202"
