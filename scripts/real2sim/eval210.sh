#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec 9>outputs/.bottle-sweep.lock
flock -n 9 || { echo 'Another evaluation is active.'; exit 1; }
root=outputs/tropicana50/prompts210
if [[ ${1:-} == --clearance-only ]]; then root+=-v6; fi
mkdir -p "$root"
cp scripts/real2sim/prompt210.html "$root/index.html"
if [[ ${1:-} == --clearance-only ]]; then
    sed -i "s/TROPICANA V5/TROPICANA V6 · 3 CM CLEARANCE ONLY/" "$root/index.html"
fi
if ! systemctl --user is-active --quiet ora-tropicana-view.service; then
    systemd-run --user --collect --unit=ora-tropicana-view /usr/bin/python3 -m http.server 8678 --bind 127.0.0.1 --directory "$PWD/outputs/tropicana50"
fi
export EGL_PLATFORM=surfaceless MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1
py=envs/abc-sim/.venv/bin/python
"$py" - "$root" <<'PY'
import cv2, sys
im=cv2.imread('outputs/tropicana50/v5/layouts.jpg')
assert cv2.imwrite(sys.argv[1] + '/layouts.jpg',im[:3*len(im)//5])
PY
exec "$py" -u -m scripts.real2sim.prompt210 "$@"
