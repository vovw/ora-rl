"""Capture Ora Home on real YAM hardware, park on SIGINT, then disable motors."""

import argparse
import json
import signal
import time
from datetime import datetime
from pathlib import Path

from PIL import Image


def check_station(station):
    status = station.fault_state()
    if status["faults"] or len(status["arms"]) != 2:
        raise RuntimeError(f"Station unavailable: {status}")


def move(station, command):
    check_station(station)
    result = command(lambda _: None)
    check_station(station)
    if not result["reached"] or result["skipped_arms"]:
        raise RuntimeError(f"Both arms must reach the requested pose: {result}")


def save_capture(station, directory):
    # Use the station's timestamp-checked observation and real camera pipeline.
    obs = station.capture()
    check_station(station)
    for label, frame in zip(("top", "left", "right"), obs["images"], strict=True):
        Image.fromarray(frame).save(directory / f"{label}.png")
    metadata = {"rig": station.rig_name, "q": obs["q"].tolist(), "state": obs["state"].tolist()}
    (directory / "pose.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved three Home images and measured pose in {directory}", flush=True)


def run(factory, directory):
    # Never raise KeyboardInterrupt inside a motion, SDK initialization or motor cleanup.
    interrupts = 0

    def request_stop(signum, frame):
        nonlocal interrupts
        interrupts += 1

    def wait_for(count):
        while interrupts < count:
            time.sleep(0.05)

    previous = signal.signal(signal.SIGINT, request_stop)
    failed = False
    try:
        print("Starting real station. Ctrl+C requests Zero Joint, then motor disable.", flush=True)
        station = factory()
        try:
            try:
                if not interrupts:
                    move(station, station.home)
                    time.sleep(0.4)
                    if not interrupts:
                        save_capture(station, directory)
            except Exception as exc:
                failed = True
                print(f"Home/capture failed: {exc}", flush=True)

            print("Ctrl+C once to return to Zero Joint. Keep the path clear.", flush=True)
            wait_for(1)
            print("Returning to Zero Joint. A second Ctrl+C queues shutdown.", flush=True)
            try:
                move(station, station.zero)
            except Exception as exc:
                failed = True
                # An early second press must not cut torque after an unsuccessful return.
                required = interrupts + 1
                print(f"ZERO NOT CONFIRMED: {exc}\nSupport both arms, then Ctrl+C to disable in place.", flush=True)
                wait_for(required)
            else:
                print("Holding Zero Joint. Support arms, then Ctrl+C to disable motors.", flush=True)
                wait_for(2)
        finally:
            print("Closing station and disabling motors...", flush=True)
            station.close()
            print("Station shutdown completed.", flush=True)
    finally:
        signal.signal(signal.SIGINT, previous)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rig", choices=("yam_box", "yam"), default="yam_box")
    parser.add_argument("--out", type=Path, default=Path("outputs/real2sim/real"))
    args = parser.parse_args()
    from ora.playground.stations.yam_real import YamRealStation
    from ora.robot.yam_hardware import read_devices

    read_devices()
    directory = args.out / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    directory.mkdir(parents=True)
    return run(lambda: YamRealStation(rig=args.rig, view=False), directory)


if __name__ == "__main__":
    raise SystemExit(main())
