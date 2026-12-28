#!/usr/bin/env bash
# Yambox hosts MuJoCo and results. The 4090 runs only the base FP8 policy.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=bottle-sweep
port=8677
unit=ora-bottle-view
extra=()
if [[ ${1:-} == --tropicana ]]; then
    shift
    name=tropicana50
    port=8678
    unit=ora-tropicana-view
    extra=(--tropicana)
fi
webroot="$PWD/outputs/$name"
out="$webroot"
route=/
if [[ $name == tropicana50 ]]; then
    if [[ ${1:-} == --wide ]]; then
        shift
        extra+=(--wide)
    elif [[ ${1:-} == --fixed-box ]]; then
        shift
        extra+=(--fixed-box)
        route=/v7/
        out="$webroot/v7"
    elif [[ ${1:-} == --zoned ]]; then
        shift
        extra+=(--zoned)
        route=/v5/
        out="$webroot/v5"
    elif [[ ${1:-} == --guarded ]]; then
        shift
        extra+=(--guarded)
        route=/v4/
        out="$webroot/v4"
    elif [[ ${1:-} == --vertical ]]; then
        shift
        extra+=(--vertical)
        route=/v2/
        out="$webroot/v2"
    else
        route=/v3/
        out="$webroot/v3"
    fi
fi
mkdir -p "$out"
if [[ $name == tropicana50 ]]; then
    sed -e 's/100 LAYOUTS/TROPICANA · 50 LAYOUTS/' -e 's/all 100 starting/all 50 starting/'         -e 's@0 / 100 saved@0 / 50 saved@' -e 's/max="100"/max="50"/'         -e 's/Ora · Two bottles/Ora · Tropicana/' scripts/real2sim/bottle_sweep.html > "$out/index.html"
    if [[ $route == /v4/ || $route == /v5/ || $route == /v7/ ]]; then
        check="outputs/tropicana50-${out##*/}-check"
        python3 - "$out/index.html" "$check" <<'PYTHON'
from pathlib import Path
import sys, json, html
p = Path(sys.argv[1])
prompt = json.loads((Path(sys.argv[2]) / "config.json").read_text())["prompt"]
page = p.read_text().replace("TROPICANA · 50 LAYOUTS", "TROPICANA V4 · 3 CM ARM CLEARANCE · 50 LAYOUTS")
if sys.argv[2].endswith("v5-check"):
    page = page.replace("TROPICANA V4", "TROPICANA V5 · LEFT / RIGHT ZONES")
if sys.argv[2].endswith("v7-check"):
    page = page.replace("TROPICANA V4", "TROPICANA V7 · FIXED BOX").replace("Box displacement over 5 cm costs .05 once.", "The box is fixed throughout each attempt.")
page = page.replace("<main>", "<p>" + html.escape(prompt) + "</p><main>")
page = page.replace("r.stop]", "r.blocked_pair ? r.stop+' · '+r.blocked_pair : r.stop]")
p.write_text(page)
PYTHON
        cp "$check/live.jpg" "$out/layouts.jpg"
        cp "$check/layouts.json" "$out/layouts.json"
    elif [[ $route == /v3/ ]]; then
        sed -i 's/TROPICANA · 50 LAYOUTS/TROPICANA V3 · HORIZONTAL BOX · 50 LAYOUTS/' "$out/index.html"
        cp outputs/tropicana50-v3-check/live.jpg "$out/layouts.jpg"
        cp outputs/tropicana50-v3-check/layouts.json "$out/layouts.json"
    elif [[ $route == /v2/ ]]; then
        sed -i 's/TROPICANA · 50 LAYOUTS/TROPICANA V2 · 28–36 CM FORWARD · 50 LAYOUTS/' "$out/index.html"
        cp outputs/tropicana50-v2-check/live.jpg "$out/layouts.jpg"
        cp outputs/tropicana50-v2-check/layouts.json "$out/layouts.json"
    elif [[ -s outputs/tropicana50-check/live.jpg ]]; then
        cp outputs/tropicana50-check/live.jpg "$out/layouts.jpg"
    fi
else
    cp scripts/real2sim/bottle_sweep.html "$out/index.html"
fi
if ! systemctl --user is-active --quiet "$unit.service"; then
    systemd-run --user --collect --unit="$unit" /usr/bin/python3 -m http.server "$port" --bind 127.0.0.1 --directory "$webroot"
    sleep 1
fi
curl -fsS "http://127.0.0.1:$port$route" | cmp - "$out/index.html"
echo "Dashboard on Yambox http://127.0.0.1:$port$route"
[[ ${1:-} == --viewer ]] && exit 0
exec 9>outputs/.bottle-sweep.lock
flock -n 9 || { echo 'An evaluation is already active.'; exit 1; }
if [[ -f $out/progress.json ]] && grep -q '"status": "Complete"' "$out/progress.json"; then
    echo 'All results are saved.'; exit 0
fi
export EGL_PLATFORM=surfaceless MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1
py=envs/abc-sim/.venv/bin/python
url=ws://127.0.0.1:18227
"$py" - "$url" <<'PYTHON'
import asyncio
import sys
from ora.robot.client import StreamingPolicyClient

async def check():
    async with asyncio.timeout(15):
        async with StreamingPolicyClient(sys.argv[1]) as policy:
            hello = policy.hello
            if hello["state_dim"] != 20 or hello["action_dim"] != 20 or hello["action_horizon"] != 5:
                raise SystemExit("Incompatible Ora action or state dimensions")
            print("Ora connected. Context limit", hello["max_context_tokens"])

try:
    asyncio.run(check())
except Exception as exc:
    sys.exit(f"Ora unavailable ({type(exc).__name__}). Run bash scripts/real2sim/serve_4090.sh and wait for READY.")
PYTHON
exec "$py" -u -m scripts.real2sim.bottle_sweep "${extra[@]}" --out "$out" --url "$url"
