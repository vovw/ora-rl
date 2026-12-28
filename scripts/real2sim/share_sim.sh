#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
out="$PWD/outputs/home-fit/episode1"
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
cp -r "$out/sim" "$temp/sim"
cp scripts/real2sim/START_HERE.md "$temp/sim/"
printf 'mujoco==4.0.1\nnumpy\n' > "$temp/sim/requirements.txt"
python3 - "$temp/sim/fit.json" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
data=json.loads(p.read_text())
for item in data['calibration'].values():
    item.pop('serial',None)
data['run']='episode1'
p.write_text(json.dumps(data,indent=2))
PY
sed -i 's@../yam-bottle-sim.zip@START_HERE.md@g;s@Download simulator@Setup instructions@g;s@href="../">Camera alignment@href="SIM.md">Calibration notes@g' "$temp/sim/index.html"
(cd "$temp" && zip -qr yam-bottle-sim-share.zip sim -x '*__pycache__*' '*.pyc')
cp "$temp/yam-bottle-sim-share.zip" "$out/"
