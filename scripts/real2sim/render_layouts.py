"""Compare four independent seeded MuJoCo simulations at 1x."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import mujoco as mj
from bottle_sim import BottleSim
from tropicana import OUT
from two_bottle_reward import TwoBottleReward


def main():
    seeds = [4, 32, 40, 1]
    sims = [BottleSim(OUT, seed=n) for n in seeds]
    motions = [s.replay(OUT) for s in sims]
    scores = [TwoBottleReward(s) for s in sims]
    cam = "top"
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
    target = OUT / "layouts.next.mp4"
    with (
        mj.Renderer(sims[0].model, height=360, width=640) as r,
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
                "1280x720",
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
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(target),
            ],
            stdin=subprocess.PIPE,
        ) as proc,
    ):
        for frames in zip(*motions, strict=True):
            results = [score.step() for score in scores]
            if frames[0] % 2:
                continue
            canvas = Image.new("RGB", (1280, 720))
            draw = ImageDraw.Draw(canvas)
            for i, s in enumerate(sims):
                x, y = i % 2 * 640, i // 2 * 360
                r.update_scene(s.data, camera=cam)
                canvas.paste(Image.fromarray(r.render()), (x, y))
                draw.rectangle((x, y, x + 639, y + 359), outline="#112326", width=2)
                draw.rounded_rectangle((x + 12, y + 12, x + 146, y + 44), radius=6, fill="#112326")
                draw.text(
                    (x + 24, y + 18),
                    f"Seed {seeds[i]:02d}  ·  {results[i]['settled_bottles']}/2",
                    fill="#92f2cf",
                    font=font,
                )
            if not frames[0]:
                canvas.save(OUT / "layouts.next.jpg", quality=95)
                for _ in range(28):
                    proc.stdin.write(canvas.tobytes())
            proc.stdin.write(canvas.tobytes())
        for _ in range(15):
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0
        assert all(result["success"] for result in results)
    target.replace(OUT / "layouts.mp4")
    (OUT / "layouts.next.jpg").replace(OUT / "layouts.jpg")
    print(results)


if __name__ == "__main__":
    main()
