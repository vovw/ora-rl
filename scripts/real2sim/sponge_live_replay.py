"""Render fixed-box trajectories from the training station with their original scene seeds."""
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from scripts.real2sim.sponge import AnchoredSpongeSim, ROOT

os.environ["ORA_SPONGE_STARTS"] = str(ROOT / "outputs/sponge-mixed-starts/scenes.json")


def render(sim, renderer, seed, source, output):
    sim.spawn(seed)
    with np.load(source, allow_pickle=False) as trace:
        poses, rewards, inside = trace["qpos"], trace["rewards"], trace["inside"]
    assert poses.shape == (len(rewards) + 1, sim.model.nq)
    np.testing.assert_allclose(poses[0], sim.data.qpos, atol=1e-6)
    tmp = output.with_suffix(".partial")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "960x540",
           "-r", "10", "-i", "-", "-vcodec", "libx264", "-preset", "veryfast", "-threads", "3",
           "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", "-f", "mp4", str(tmp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in [*range(0, len(rewards), 3), len(rewards)]:
            sim.data.qpos[:] = poses[i]
            mj.mj_forward(sim.model, sim.data)
            renderer.update_scene(sim.data, camera="top")
            frame = renderer.render()[180:,160:1120].copy()
            label = f"{i/30:04.1f}s    {int(sum(inside[i-1])) if i else 0}/4    Score {rewards[i-1] if i else 0:.2f}"
            cv2.rectangle(frame, (0, 506), (344, 540), (16, 30, 43), -1)
            cv2.putText(frame, label, (11, 530), cv2.FONT_HERSHEY_SIMPLEX, .64, (235, 249, 251), 1, cv2.LINE_AA)
            proc.stdin.write(frame.tobytes())
    if proc.returncode:
        raise RuntimeError("Video encoding failed")
    tmp.replace(output)


def main(remote, run, view):
    assert re.fullmatch(r"/opt/sponge4h-[0-9-]+", run)
    cache = view.parent / Path(run).name
    cache.mkdir(exist_ok=True)
    sim = AnchoredSpongeSim()
    with mj.Renderer(sim.model, height=720, width=1280) as renderer:
        while True:
            d = json.loads((view / "metrics.json").read_text())
            pending = 0
            for batch in d["batches"]:
                i = int(batch["index"])
                for row in batch["episodes"]:
                    if row["status"] in ("queued", "running") or not row["chunks"]:
                        continue
                    seed, attempt = int(row["seed"]), int(row["attempt"])
                    name = f"{i}-{seed}-{attempt}"
                    out = view / (name+".mp4")
                    if out.exists():
                        continue
                    base = f"{run}/iter-{i:04d}"
                    file = cache / (name+".npz")
                    try:
                        if not file.exists():
                            def get(path):
                                return subprocess.check_output(shlex.split(remote)+["cat "+path],timeout=40)
                            meta = json.loads(get(f"{base}/live/{seed}-{attempt}.json"))
                            assert re.fullmatch(r"seed-\d+-[0-9a-f]+\.npz", meta["trace"])
                            file.write_bytes(get(base+"/traces/"+meta["trace"]))
                        render(sim, renderer, seed, file, out)
                        print(time.ctime(), out, flush=True)
                    except Exception as exc:
                        pending += 1
                        print(time.ctime(), name, exc, flush=True)
            if d["state"] != "Running" and not pending:
                (view.parent / "render.done").touch()
                return
            time.sleep(15)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
