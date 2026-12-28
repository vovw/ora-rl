"""Render each policy camera at 30 Hz from SpongeRL physics traces."""

import argparse
import shutil
import subprocess
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco as mj
import numpy as np

from ora.playground.stations.yam_sponge import TASK, make
from ora.robot.protocol import encode_jpeg_rgb

VIEWS = {"top": "960x540", "left_wrist": "640x360", "right_wrist": "640x360", "cameras": "1280x1144"}


def frame_rgb(im):
    encoded = np.frombuffer(encode_jpeg_rgb(im, quality=85), np.uint8)
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def render(st, ep, folder, public):
    name = f"ep-{ep}"
    out = folder / name
    st.reset(ep - 1, TASK)
    s = st.sim
    with np.load(out / "trace.npz") as data:
        poses, rewards = data["qpos"], data["reward"]
    np.testing.assert_allclose(poses[0], s.data.qpos, atol=1e-8)
    assert len(poses) == len(rewards) + 1
    print(name, len(rewards), flush=True)
    with ExitStack() as stack:
        writers = {}
        for key, size in VIEWS.items():
            args = [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-s",
                size,
                "-pix_fmt",
                "bgr24",
                "-r",
                "30",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-g",
                "30",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out / f"{key}.tmp.mp4"),
            ]
            writers[key] = stack.enter_context(subprocess.Popen(args, stdin=subprocess.PIPE))
        grid = np.full((1144, 1280, 3), (34, 27, 22), np.uint8)
        for i, q in enumerate(poses[:-1]):
            s.data.qpos[:] = q
            mj.mj_forward(s.model, s.data)
            top, left, right = map(frame_rgb, st.views())
            grid[:32] = (34, 27, 22)
            grid[32:752] = cv2.resize(top, (1280, 720), interpolation=cv2.INTER_LINEAR)
            grid[784:, :640], grid[784:, 640:] = left, right
            for x, y, label in [
                (14, 23, f"TOP   /   MUJOCO    +    EPISODE {ep}"),
                (893, 23, f"{i / 30:05.2f} s       REWARD  {rewards[i - 1] if i else 0:.1f}"),
                (14, 775, "LEFT WRIST"),
                (654, 775, "RIGHT WRIST"),
            ]:
                if y == 23 or i == 0:
                    cv2.putText(grid, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (127, 222, 255), 1, cv2.LINE_AA)
            if i == 0:
                cv2.imwrite(str(out / "cameras.jpg"), grid)
            for proc, frame in zip(writers.values(), (top, left, right, grid), strict=True):
                proc.stdin.write(frame.tobytes())
            if i % 150 == 149:
                print(name, i + 1, flush=True)
    for key, proc in writers.items():
        if proc.returncode:
            raise RuntimeError(f"Could not encode {key}")
        (out / f"{key}.tmp.mp4").replace(out / f"{key}.mp4")
    if public:
        dest = public / name
        dest.mkdir(exist_ok=True, parents=True)
        for f in ["cameras.jpg", *(key + ".mp4" for key in VIEWS)]:
            shutil.copyfile(out / f, dest / (f + ".part"))
            (dest / (f + ".part")).replace(dest / f)
    print(name, "ready", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("episodes", type=int, nargs="+")
    p.add_argument("--folder", type=Path, default=Path("outputs/sponge"))
    p.add_argument("--public", type=Path)
    a = p.parse_args()
    cv2.setNumThreads(1)
    st = make(SimpleNamespace(task=TASK, seed=0))
    try:
        for ep in a.episodes:
            render(st, ep, a.folder, a.public)
    finally:
        st.close()
