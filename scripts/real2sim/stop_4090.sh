#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/rig_env.sh"
# Stop only the dedicated Ora evaluation service on the 4090.
set -eu
ssh -o ConnectTimeout=10 "${ORA_SSH_HOST:?Set ORA_SSH_HOST in .real2sim.local or your environment}" 'bash -s' <<'REMOTE'
set -euo pipefail
listener=$(ss -lntHp 'sport = :18067')
if [[ -n $listener ]]; then
    pid=$(sed -nE 's/.*pid=([0-9]+),.*/\1/p' <<<"$listener")
    [[ $pid =~ ^[0-9]+$ ]] || { echo "Cannot identify one listener. No changes."; exit 1; }
    unit=$(grep -oE 'ora-bottle-[0-9]+-[0-9]+\.service$' "/proc/$pid/cgroup" || true)
    if [[ -z $unit || $(systemctl --user show "$unit" -p MainPID --value) != "$pid" ]] ||
        ! grep -Fxzq "$HOME/Ora/serving/sglang/serve.py" "/proc/$pid/cmdline" ||
        ! grep -Fxzq "$HOME/Ora/.cache/models/ora-fp8-main" "/proc/$pid/cmdline"; then
        echo "Listener does not match the Ora evaluation service. No changes."
        exit 1
    fi
    clients=$(ss -ntH state established 'sport = :18067')
    [[ -z $clients ]] || { echo "SGLang has active connections. No changes."; exit 1; }
    echo "Stopping $unit (PID $pid)"
    systemctl --user stop "$unit"
    if systemctl --user is-active --quiet "$unit" || [[ -e /proc/$pid ]]; then
        echo "Could not verify shutdown"; exit 1
    fi
    echo "Ora SGLang service stopped."
else
    echo "No listener on evaluation port 18067."
fi
ss -lntp 'sport = :18067'
nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv -i 0
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
REMOTE
