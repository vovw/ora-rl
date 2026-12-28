"""Create a silent MuJoCo replay. No cameras or hardware are opened."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
import subprocess
from PIL import Image
import numpy as np
import mujoco as mj
from bottle_sim import BottleSim
from tropicana import OUT
from two_bottle_reward import TwoBottleReward


def render():
    sim = BottleSim(OUT, seed=0)
    reward = TwoBottleReward(sim)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.70, -0.055, 0.846]
    cam.azimuth = 0
    cam.elevation = -13
    cam.distance = 0.42
    with (
        mj.Renderer(sim.model, height=540, width=960) as r,
        subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-video_size",
                "960x540",
                "-framerate",
                "15",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-threads",
                "4",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(OUT / "pick.mp4"),
            ],
            stdin=subprocess.PIPE,
        ) as proc,
    ):
        for frame in sim.replay(OUT):
            result = reward.step()
            if frame % 2:
                continue
            if frame == 0:
                r.update_scene(sim.data, camera=cam)
                photo = r.render()
                Image.fromarray(photo).save(OUT / "poster.jpg", quality=95)
                for _ in range(30):
                    proc.stdin.write(photo.tobytes())
                for camera in ["left", "right", "top"]:
                    r.update_scene(sim.data, camera=camera)
                    Image.fromarray(r.render()).save(OUT / (camera + ".jpg"), quality=95)
            cam.azimuth = 0
            cam.distance = 0.75
            cam.elevation = -47
            cam.lookat[:] = [0.60, -0.04, 0.91]
            r.update_scene(sim.data, camera=cam)
            photo = r.render()
            proc.stdin.write(photo.tobytes())
        cam.lookat[:] = [0.71, -0.035, 0.82]
        cam.azimuth = 34
        cam.elevation = -38
        cam.distance = 0.43
        r.update_scene(sim.data, camera=cam)
        photo = r.render()
        for _ in range(30):
            proc.stdin.write(photo.tobytes())
        Image.fromarray(photo).save(OUT / "placed.jpg", quality=95)
        proc.stdin.close()
        assert proc.wait() == 0
    assert result["success"] and not sim.data.warning.number.any()
    print(result)


if __name__ == "__main__":
    render()
