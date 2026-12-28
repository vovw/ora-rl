"""Render recorded MuJoCo states from ora_eval, without replaying the controller."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from scripts.real2sim.bottle_sim import BottleSim
from scripts.real2sim.ora_eval import optics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--scene", type=Path, default=Path("ora_sim/ora_eval_scene"))
    args = parser.parse_args()
    out = args.run
    sim = BottleSim(args.scene)
    m, d = sim.model, sim.data
    maps = optics(args.scene / "lenses.json")
    with np.load(out / "trace.npz") as f:
        qpos = f["qpos"]
        assert qpos.shape == (len(f["commands"]) + 1, m.nq)
        assert np.isfinite(qpos).all()
        assert len(f["actions"]) * 5 == len(f["commands"])
        if len(f["commands"]):
            print("peak gripper closure", np.max(f["commands"][:, [6, 13]], axis=0))
    free = mj.MjvCamera()
    mj.mjv_defaultCamera(free)
    free.lookat[:] = [0.55, 0, 0.95]
    free.distance = 1.15
    free.azimuth = 50
    free.elevation = -32
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1280x720",
        "-framerate",
        "15",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "19",
        "-preset",
        "veryfast",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out / "ora.mp4"),
    ]
    with mj.Renderer(m, 360, 640) as r, subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:

        def view(camera):
            r.update_scene(d, camera=camera)
            return r.render()

        for i in [*range(0, len(qpos) - 1, 2), len(qpos) - 1]:
            d.qpos[:] = qpos[i]
            mj.mj_forward(m, d)
            wrists = [
                cv2.remap(view(name), uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                for name, uv in zip(["left", "right"], maps, strict=True)
            ]
            frame = np.vstack([np.hstack([view("top"), view(free)]), np.hstack(wrists)])
            for text, x, y in [
                (f"Overhead   {i / 30:.1f}s", 12, 25),
                ("Scene", 652, 25),
                ("Left wrist", 12, 385),
                ("Right wrist", 652, 385),
            ]:
                for thickness, color in [(4, (0, 0, 0)), (1, (255, 255, 255))]:
                    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.57, color, thickness, cv2.LINE_AA)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")
    cv2.imwrite(str(out / "final.jpg"), frame[:, :, ::-1])
    if (out / "result.json").exists():
        result = json.loads((out / "result.json").read_text())
        np.testing.assert_allclose(sim.inside(), result["inside"])
        for name, pos in result["final_positions"].items():
            np.testing.assert_allclose(d.body(name).xpos, pos, atol=1e-6)


if __name__ == "__main__":
    main()
