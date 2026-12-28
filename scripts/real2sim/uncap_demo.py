"""Scripted joint-space physics check for the nominal layout, simulation only."""

import argparse
import subprocess
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from ora.playground.stations.yam_uncap_sort import TASK, make


def plan():
    from scripts.real2sim.uncap_sort import UncapSim

    s = UncapSim()
    m, d = s.model, s.data
    home = s.observe()

    def solve(j, pos, q, sign=1, turn=0.0, tilt=0.705):
        side = ["left", "right"][j]
        idx = s.addr[j * 7 : j * 7 + 6]
        site = d.site("tcp_" + side)
        z = np.array([0, (2 * j - 1) * np.sin(tilt), -np.cos(tilt)])
        x = np.array([sign, 0, 0])
        r = np.column_stack((x, np.cross(z, x), z))

        if turn:
            r = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]]) @ r

        def err(q):
            d.qpos[idx] = q
            mj.mj_fwdPosition(m, d)
            return np.r_[site.xpos - pos, 0.10 * (site.xmat - r.ravel())]

        bounds = m.jnt_range[m.actuator_trnid[:6, 0]].T
        fit = least_squares(err, np.clip(q, *bounds), bounds=bounds)
        return fit.x, np.linalg.norm(fit.fun)

    last = home.copy()
    path = []

    def move(left, right, ticks):
        goal = last.copy()
        for j, target in enumerate([left, right]):
            if target is None:
                continue
            x, y, z, grip, angle = target
            q, e = solve(j, [x, y, z], last[j * 7 : j * 7 + 6], 2 * j - 1, angle)
            assert e < 0.001, (e, target, j, q)
            goal[j * 7 : j * 7 + 6] = q
            goal[j * 7 + 6] = grip
        for t in range(1, ticks + 1):
            path.append(last + (goal - last) * (0.5 - 0.5 * np.cos(t / ticks * np.pi)))
        last[:] = goal

    # Keep each gripper on its own side. The white barrels are on the left.
    for X, Y, A, slot, cap_x in [
        (0.622, -0.001, 0.19, 0.193, 0.649),
        (0.5165, 0.0036, -0.31, 0.223, 0.59),
        (0.745, -0.006, -0.065, 0.161, 0.705),
    ]:
        for z, g, w, ticks in [
            (0.818, 0.50, 0.046, 55),
            (0.76, 0.50, 0.046, 48),
            (0.76, 0.95, 0.046, 16),
            (0.819, 0.95, 0.046, 25),
            (0.816, 0.95, 0.099, 28),
        ]:
            move(
                (X - np.sin(A) * w, Y + np.cos(A) * w, z, g, A), (X + np.sin(A) * w, Y - np.cos(A) * w, z, g, A), ticks
            )
        move((0.61, 0.12, 0.88, 0.95, 0.65), (0.61, -0.12, 0.88, 0.95, 0), 26)
        for z, g, ticks in [(0.855, 0.95, 32), (0.826, 0.95, 16), (0.826, 0.38, 13), (0.91, 0.38, 21)]:
            move((0.627, slot, z, g, np.pi / 2), (cap_x, -0.193, z, g, 0), ticks)
        move((0.58, 0.095, 0.89, 0.5, 0), (0.58, -0.095, 0.89, 0.5, 0), 29)
    move(None, None, 36)
    return path


def demo(st, output=None):
    st.reset(0, TASK)
    s = st.sim
    m, d = s.model, s.data
    sides = np.array(
        [
            1 if m.body(i).name.startswith("left_") else -1 if m.body(i).name.startswith("right_") else 0
            for i in range(m.nbody)
        ]
    )

    controls = []

    def check(d):
        st.guard.check(d)
        if output:
            controls.append(d.ctrl.copy())
        pairs = sides[m.geom_bodyid[d.contact.geom]]
        if np.any(pairs[:, 0] * pairs[:, 1] < 0):
            raise RuntimeError(f"Cross-arm contact at {d.time}")

    last = s.observe()
    video = None
    if output:
        output.mkdir(parents=True, exist_ok=True)
        video = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-s",
                "1440x540",
                "-pix_fmt",
                "rgb24",
                "-r",
                "15",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output / "demo.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
    previous = -1
    try:
        for i, g in enumerate(plan()):
            st._advance(s, last, g, (i + 1) / 30, check)
            if output:
                controls.pop()  # _advance also checks the final forward pass
            last = g
            met = st.reward.step()
            if met["reward"] != previous:
                print(round(d.time, 2), met["reward"], flush=True)
                previous = met["reward"]
            if video and i % 2 == 0:
                top, left, right = st.views()
                frame = np.hstack([top, cv2.resize(np.vstack([left, right]), (480, 540))])
                cv2.putText(
                    frame,
                    f"Scripted    {d.time:.1f} s     Sorted {met['sorted_markers']} / 3     Reward {previous:.3f}",
                    (18, 32),
                    0,
                    0.72,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                video.stdin.write(frame.tobytes())
    finally:
        if video:
            video.stdin.close()
            if video.wait():
                raise RuntimeError("ffmpeg failed")
    print("Minimum inter-arm gap (mm)", st.guard.minimum * 1000)
    print(met)
    assert met["success"]
    if output:
        np.save(output / "controls.npy", controls)
        st.reset(0, TASK)
        st.top.update_scene(d, camera="top")
        cv2.imwrite(str(output / "full.jpg"), st.top.render()[:, :, ::-1])
        for seed in (0, 1, 2, 3):
            st.reset(seed, TASK)
            for camera, img in zip(("top", "left", "right"), st.views()):
                cv2.imwrite(str(output / f"{seed}-{camera}.jpg"), img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    st = make(SimpleNamespace(seed=0, task=TASK))
    try:
        demo(st, parser.parse_args().output)
    finally:
        st.close()
