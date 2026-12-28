"""Record three human demonstrations with Karma cameras only. Never connect to the arms."""
import argparse
import importlib.util
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["marker", "segregation", "roll-marker"])
    args = parser.parse_args()
    if not sys.stdin.isatty():
        raise SystemExit("Run in an interactive terminal.")
    spec = importlib.util.spec_from_file_location("human_capture", Path.home() / "kakad/ora/human_demo/record.py")
    capture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(capture)
    capture.COUNT = 3
    root = capture.ROOT / datetime.now().strftime(f"icl-{args.task}-%Y%m%d-%H%M%S")
    root.mkdir(mode=0o700, parents=True)
    if shutil.disk_usage(root).free < 1_500_000_000:
        raise SystemExit("Free 1.5 GB for the recordings.")
    (root / "session.json").write_text(json.dumps(dict(task=args.task, ora_home=None,
        serials=capture.SERIALS, planned_clips=capture.COUNT), indent=2))
    print("Camera only. Keep both arms parked and powered down. Saving to", root)
    rig = capture.rig().with_camera_capture(fps=capture.FPS, pixel_format="rgb8")
    readers = capture.cli.open_inference_cameras(rig)
    try:
        for i in range(1, capture.COUNT + 1):
            while True:
                input(f"{args.task} {i}/3 · Enter starts recording, Enter again stops it ")
                if capture.record_clip(root, i, readers, lambda: None):
                    break
    finally:
        capture.cli.cameras_mod.close_readers(readers)
    print("Saved all three demonstrations in", root)


if __name__ == "__main__":
    main()
