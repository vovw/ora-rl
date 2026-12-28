"""Render the scripted task and the first real command replay to MP4."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
import subprocess
import sys

import numpy as np
from bottle_sim import DEFAULT, BottleSim, mj

sim = BottleSim()
profile = sys.argv[1] if len(sys.argv) > 1 else "pick"
fps = 15
with mj.Renderer(sim.model, height=360, width=640) as r:
    with subprocess.Popen(
        [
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
            str(fps),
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
            str(DEFAULT / (profile + ".mp4")),
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for frame in sim.replay(fps=fps, profile=profile):

            def view(name):
                r.update_scene(sim.data, camera=name)
                return r.render()

            # D435 overhead and an oblique scene view above both D405 feeds.
            free = mj.MjvCamera()
            mj.mjv_defaultCamera(free)
            free.lookat[:] = [0.51, 0, 0.94]
            free.distance = 1.09
            free.azimuth = 46
            free.elevation = -32
            out = np.vstack([np.hstack([view("top"), view(free)]), np.hstack([view("left"), view("right")])])
            proc.stdin.write(out.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")
print(profile, sim.data.time, sim.data.body("bottle_1").xpos, sim.data.body("bottle_2").xpos)
