"""Replay simulated actuator commands in MuJoCo. No hardware interface."""

import argparse
import time
from pathlib import Path

import mujoco as mj
import numpy as np

if __package__:
    from .clearance import ArmGuard
else:
    from clearance import ArmGuard


def replay(headless):
    root = Path(__file__).resolve().parent
    m = mj.MjModel.from_xml_path(str(root / "scene.xml"))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    mj.mj_forward(m, d)
    guard = ArmGuard(m)
    viewer = None
    if not headless:
        from mujoco import viewer as gui

        viewer = gui.launch_passive(m, d)
        viewer.cam.type = mj.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = m.camera("top").id
    try:
        start = time.monotonic()
        for i, ctrl in enumerate(np.load(root / "controls.npy")):
            d.ctrl[:] = ctrl
            mj.mj_step(m, d)
            guard.check(d)
            if viewer and i % 16 == 0:
                if not viewer.is_running():
                    return
                viewer.sync()
                time.sleep(max(0, start + d.time - time.monotonic()))
        mj.mj_forward(m, d)
        guard.check(d)
        centers = np.array([d.body(n).xpos for n in ("cube_2", "cube_1", "cube_0")])
        print("A, F, T centers (mm)", np.round(centers * 1000, 1))
        assert np.allclose(centers[:, 2], [0.765, 0.795, 0.825], atol=0.003)
        assert np.all(np.linalg.norm(np.diff(centers[:, :2], axis=0), axis=1) < 0.0072)
        while viewer and viewer.is_running():
            viewer.sync()
            time.sleep(0.03)
    finally:
        if viewer:
            viewer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true")
    replay(parser.parse_args().headless)
