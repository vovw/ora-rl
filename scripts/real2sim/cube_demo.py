"""Scripted joint-space physics check for the nominal layout, simulation only."""

import argparse
import subprocess
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from ora.playground.stations.yam_cube_stack import TASK, make


def plan():
    from scripts.real2sim.cube_stack import CubeSim

    s = CubeSim()
    m, d = s.model, s.data
    home = s.observe()

    def solve(j, pos, q, sign=1, turn=0.0, tilt=0.0):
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

    x0, y0 = 0.520, 0.0
    for i in (0, 1, 2):
        x, y = s.data.body(s.names[i]).xpos[:2]
        j = int(y < 0)
        h = s.edge

        def goto(x, y, z, g, ticks):
            target = (x, y, z, g, 0)
            move(None if j else target, target if j else None, ticks)

        goto(x, y, 0.852, 0.22, 56)
        goto(x, y, 0.758, 0.22, 43)
        goto(x, y, 0.758, 0.85, 15)
        goto(x, y, 0.852, 0.85, 32)
        goto(x0, y0, 0.88, 0.85, 42)
        goto(x0, y0, 0.762 + i * h, 0.85, 36)
        goto(x0, y0, 0.762 + i * h, 0.20, 13)
        goto(x0, y0, 0.91, 0.20, 27)
        goto(x, y, 0.852, 0.20, 34)
        for u in np.linspace(0, 1, 56)[1:]:
            path.append(last + (home - last) * (0.5 - 0.5 * np.cos(u * np.pi)))
        last[:] = home
    move(None, None, 40)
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
                "1280x720",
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
                st.wrist.update_scene(d, camera="tower")
                side = st.wrist.render().copy()
                frame = np.vstack([np.hstack([cv2.resize(top, (640, 360)), side]), np.hstack([left, right])])
                for x, y, title in [
                    (12, 348, "TOP"),
                    (652, 348, "SIDE  /  REVIEW ONLY"),
                    (12, 708, "LEFT WRIST"),
                    (652, 708, "RIGHT WRIST"),
                ]:
                    cv2.putText(frame, title, (x, y), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.rectangle(frame, (0, 0), (1280, 40), (19, 27, 32), -1)
                cv2.putText(
                    frame,
                    f"Scripted    {d.time:.1f} s      Bottom to top    A  /  F  /  T      Reward {previous:.3f}",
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
    print("Inter-arm clearance check passed")
    print(met)
    assert met["success"]
    if output:
        np.save(output / "controls.npy", controls)
        st.wrist.update_scene(d, camera="tower")
        cv2.imwrite(str(output / "tower.jpg"), st.wrist.render()[:, :, ::-1])
        st.reset(0, TASK)
        st.top.update_scene(d, camera="top")
        cv2.imwrite(str(output / "full.jpg"), st.top.render()[:, :, ::-1])
        for seed in (0, 3, 5, 8):
            print(seed, end=" ")
            st.reset(seed, TASK)
            print(s.letters, s.names)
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
