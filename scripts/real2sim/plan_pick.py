"""Generate the layout-dependent simulation-only pick trajectory, never a hardware controller."""

import mujoco as mj
import numpy as np

if __package__:
    from .bottle_sim import DEFAULT, BottleSim
else:
    from bottle_sim import DEFAULT, BottleSim
from scipy.optimize import least_squares

import argparse
from pathlib import Path


def solve(s, side, pos, q, theta=0.47, yaw=0):
    m, d = s.model, s.data
    idx = s.addr[0:6] if side == "left" else s.addr[7:13]
    r = np.array(
        [
            [-np.sin(yaw), -np.cos(yaw) * np.sin(theta), np.cos(yaw) * np.cos(theta)],
            [np.cos(yaw), -np.sin(yaw) * np.sin(theta), np.sin(yaw) * np.cos(theta)],
            [0, -np.cos(theta), -np.sin(theta)],
        ]
    )
    r[:, 0] = np.cross(r[:, 1], r[:, 2])
    site = d.site("tcp_" + side)

    def err(q):
        d.qpos[idx] = q
        mj.mj_fwdPosition(m, d)
        return np.r_[site.xpos - pos, 0.1 * (site.xmat - r.ravel())]

    bounds = m.jnt_range[m.actuator_trnid[0:6, 0]].T
    fit = least_squares(err, np.clip(q, *bounds), bounds=bounds)
    if np.linalg.norm(fit.fun) > 0.002:
        raise RuntimeError(f"Unreachable {side} target {pos}")
    return fit.x


def plan(s):
    juice = s.tropicana
    carry = (1.154 if s.layout_seed else 1.092) if juice else 1.15
    home = s.observe()
    last = home.copy()
    trajectory = [last.copy()]

    def move(q, sec):
        for u in np.linspace(0, 1, int(sec * 30) + 1)[1:]:
            trajectory.append(last + (q - last) * (0.5 - 0.5 * np.cos(np.pi * u)))
        last[:] = q

    targets = [
        ("right", 0.713, -0.259, 0.969, 0.765, -0.04, 0.5, 0),
        ("left", 0.703, 0.127, 0.975, 0.655, -0.03, -0.55, 0),
    ]
    if juice and s.layout_seed:
        targets = []
        for index, (x, y, *_) in enumerate(sorted(s.layout().values(), key=lambda p: p[0])):
            side = "left" if y >= 0 else "right"
            base = s.data.body(side + "_base").xpos
            angle = np.arctan2(y - base[1], x - base[0])
            targets.append(
                (side, x, y, 0.907, 0.765 if index == 0 else 0.655, -0.032, -0.52 if side == "left" else 0.52, angle)
            )
    for side, x, y, z, dx, dy, yaw, angle in targets:
        if juice and not s.layout_seed:
            z = 0.907
        j = 0 if side == "left" else 7

        def goto(x, y, z, yaw, t):
            v = last.copy()
            initial = last[j : j + 6].copy()
            if juice and s.layout_seed:
                initial[0] = yaw
            v[j : j + 6] = solve(s, side, [x, y, z], initial, yaw=yaw)
            move(v, t)

        def grip(value):
            v = last.copy()
            v[j + 6] = value
            move(v, 0.5)
            move(v, 0.45)

        goto(x, y, 1.112, angle, 2)
        goto(x, y, z, angle, 1.2)
        grip(0.82)
        goto(x, y, carry, angle, 1.6)
        goto(dx, dy, carry, yaw, 2.1)
        goto(dx, dy, 0.949 if juice else 1.023, yaw, 1.35)
        grip(0)
        goto(dx, dy, carry, yaw, 1.25)
        move(home, 2)
    move(home, 0.5)
    return np.arange(len(trajectory)) / 30, np.array(trajectory)


def generate(root=DEFAULT):
    t, actions = plan(BottleSim(root, seed=0))
    np.savez(root / "pick.npz", t=t, action=actions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT)
    generate(parser.parse_args().root)
