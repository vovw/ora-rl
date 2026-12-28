#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/rig_env.sh"
# Keep this window open. Only a server started here is stopped on exit.
set -euo pipefail
host="${ORA_SSH_HOST:?Set ORA_SSH_HOST in .real2sim.local or your environment}"
sock=$HOME/.ssh/ora4090-session
own_ssh=no
unit=
forward=
if ! ssh -S "$sock" -O check "$host" 2>/dev/null; then
    sock=$(mktemp -d)/control
    ssh -M -S "$sock" -fN -o ServerAliveInterval=20 "$host"
    own_ssh=yes
fi
remote() { ssh -S "$sock" -o BatchMode=yes "$host" "$@"; }
cleanup() {
    if [[ -n $forward ]]; then
        ssh -S "$sock" -O cancel -L "$forward" "$host" 2>/dev/null || true
    fi
    if [[ -n $unit ]]; then
        remote "systemctl --user stop $unit.service" 2>/dev/null || true
    fi
    if [[ $own_ssh == yes ]]; then
        ssh -S "$sock" -O exit "$host" 2>/dev/null || true
        rmdir "$(dirname "$sock")" || true
    fi
}
trap cleanup EXIT

# Inspect the serving process itself rather than guessing from a scheduler PID.
port=$(remote 'python3 -' <<'PY'
import os, pathlib, subprocess, re, sys
root = pathlib.Path.home() / "Ora"
listeners = subprocess.check_output(["ss","-lntHp"],text=True)
for path in pathlib.Path("/proc").glob("[0-9]*/cmdline"):
    try:
        if path.stat().st_uid != os.getuid():
            continue
        args = path.read_bytes().decode(errors="replace").strip("\0").split("\0")
    except OSError:
        continue
    if str(root/"serving/sglang/serve.py") not in args:
        continue
    def opt(key, default=""):
        return args[args.index(key)+1] if key in args else default
    port = opt("--port")
    if not port.isdigit() or not any(re.search(rf"127\.0\.0\.1:{port}\s", line) and
                                      f"pid={path.parent.name}," in line for line in listeners.splitlines()):
        continue
    print("Existing Ora", path.parent.name, opt("--checkpoint"), "port", port, file=sys.stderr)
    if (opt("--checkpoint") != str(root/".cache/models/ora-fp8-main") or
        opt("--quantization") != "fp8" or int(opt("--max-context-tokens","0")) < 65536):
        continue
    if subprocess.check_output(["ss","-ntH","state","established",f"sport = :{port}"]):
        print("Existing server has connected clients. Wait for them to finish.",file=sys.stderr)
        continue
    print(port)
    break
PY
)
if [[ -n $port ]]; then
    [[ $port =~ ^[0-9]+$ ]] || exit 1
    echo "Reusing idle base Ora on port $port. It will stay running on exit."
else
    port=18067
    unit=ora-bottle-$(date +%s)-$$
    remote "bash -s -- $unit" <<'REMOTE'
set -euo pipefail
cd "$HOME/Ora"
ckpt="$PWD/.cache/models/ora-fp8-main"
test -s "$ckpt/config.json" || { echo "Missing $ckpt"; exit 1; }
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
if ((free<17500)) || ss -lntH 'sport = :18067' | grep -q LISTEN; then
    echo "No compatible idle server. GPU has $free MiB free. Check active jobs and port 18067."
    nvidia-smi
    ss -lntp | grep -E 'python|18067' || true
    exit 1
fi
echo "Starting base Ora FP8 with 65536 tokens"
systemd-run --user --collect --unit="$1" --working-directory="$PWD" \
    --setenv="PATH=$HOME/.local/bin:$PATH" --setenv=OMNI_ATTENTION_BACKEND=flashinfer \
    --setenv="ONE_MODEL_ROOT=$PWD" /bin/bash serving/sglang/run.sh "$ckpt" 0 18067 \
    --quantization fp8 --max-clients 1 --max-context-tokens 65536 --prefill-graph off
for ((i=0;i<480;i++)); do
    systemctl --user is-active --quiet "$1.service" || break
    if ss -lntH 'sport = :18067' | grep -q LISTEN; then exit 0; fi
    sleep 1
done
journalctl --user -u "$1.service" -n 40 --no-pager
exit 1
REMOTE
fi
mapping=127.0.0.1:18227:127.0.0.1:$port
ssh -S "$sock" -O forward -L "$mapping" "$host"
forward=$mapping
echo 'READY on Yambox ws://127.0.0.1:18227. Keep this window open. Ctrl+C closes the tunnel.'
while sleep 15; do
    remote "ss -lntH 'sport = :$port' | grep -q LISTEN" || { echo "Server disconnected"; exit 1; }
done
