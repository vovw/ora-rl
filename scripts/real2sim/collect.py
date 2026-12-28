"""Launch Karma's own teleop recorder with this station's calibrated camera map."""

import argparse
import json
import os
import shlex
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/real2sim"
KARMA = Path.home() / "karma"
VIEWS = {"top": "top", "left_wrist": "left", "right_wrist": "right"}
TASK = "Pick up the maroon and orange bottles and place both in the brown box."


def command(asic_to_sdk, count, bottle_home=False):
    calibration = json.loads((BASE / "calibration/intrinsics.json").read_text())
    serials = {sdk: asic for asic, sdk in asic_to_sdk.items()}
    name = datetime.now().strftime("bottles-%Y%m%d-%H%M%S-%f")
    if bottle_home:
        name += "-demo"
    args = [
        str(KARMA / ".venv/bin/karma"),
        "teleop",
        "--record",
        "--rig",
        "yam_bimanual",
        "--arm",
        "both",
        "--interface",
        "left=can_left",
        "--interface",
        "right=can_right",
        "--ora-bottle-home" if bottle_home else "--ora-home",
        "--num-episodes",
        str(count),
        "--fps",
        "30",
        "--camera-size",
        "1280",
        "720",
        "--repo-id",
        f"local/{name}",
        "--root",
        str(BASE / "trials" / name),
        "--task",
        TASK,
        "--open-quest",
    ]
    for role, key in VIEWS.items():
        serial = calibration[key]["serial"]
        if serial not in serials:
            raise SystemExit(f"Missing {role} RealSense {serial}")
        args.extend(["--camera-serial", f"{role}={serials[serial]}"])
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="start Karma and move both arms to Ora Home")
    parser.add_argument("--episodes", type=int, default=10, choices=range(1, 11))
    parser.add_argument("--bottle-home", action="store_true", help="use the public Ora bottle demo start")
    args = parser.parse_args()
    from openpi_control.cameras import sdk_present_asic_serials

    argv = command(sdk_present_asic_serials(), args.episodes, args.bottle_home)
    print(shlex.join(argv), flush=True)
    if args.live:
        os.environ["ORA_ROOT"] = str(ROOT)
        os.chdir(KARMA)
        os.execv(argv[0], argv)


if __name__ == "__main__":
    main()
