"""Save examples of the policy inputs from the real training adapter."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
from types import SimpleNamespace
from pathlib import Path
import cv2
import numpy as np
from ora.playground.stations.yam_roll_marker import make, TASK


def main():
    out = Path("outputs/home-fit/marker/roll-marker")
    out.mkdir(exist_ok=True, parents=True)
    st = make(SimpleNamespace(task=TASK, seed=0))
    try:
        for seed in (0, 1, 2, 3, 4, 101, 102):
            st.reset(seed, TASK)
            top, left, right = st.capture()["images"]
            grid = np.vstack([top, cv2.resize(np.hstack([left, right]), (960, 270))])
            cv2.imwrite(str(out / f"seed-{seed}.jpg"), grid[:, :, ::-1])
    finally:
        st.close()
    (out / "index.html").write_bytes(Path(__file__).with_name("roll_viewer.html").read_bytes())


if __name__ == "__main__":
    main()
