"""Offline SpongeRL joint-4 checks. Run with -m scripts.real2sim.sponge_oscillation path/to/ep-37.
No server, policy, or robot. Writes oscillation.html to the episode's parent.
"""

import argparse
import copy
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from ora.playground.stations.yam_bottles import BottleStation
from scripts.real2sim.sponge import SpongeSim


def probe(seed, pose, lag, damping):
    """Synthetic position feedback, approximately matching within-chunk target convergence."""
    sim = SpongeSim()
    sim.spawn(seed)
    m, d = sim.model, sim.data
    j = m.actuator("left_joint4").id
    m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
    m.actuator_biasprm[j, 2] = -damping
    d.qpos[:] = pose
    mj.mj_forward(m, d)
    home = tail = sim.observe()
    history = []
    out = []
    for chunk in range(90):
        history.append(sim.observe()[j])
        target = home.copy()
        target[j] = history[max(0, chunk - lag)] if chunk else home[j] + 0.04
        start = tail.copy()
        for k, alpha in enumerate([0.75, 0.92, 0.975, 0.992, 1.0]):
            cmd = start + alpha * (target - start)
            BottleStation._advance(sim, tail, cmd, (chunk * 5 + k + 1) / 30)
            out.append(sim.observe()[j] - home[j])
            tail = cmd
    return np.rad2deg(out)


def replay(seed, a):
    sim = SpongeSim()
    sim.spawn(seed)
    m, d = sim.model, sim.data
    j = m.actuator("left_joint4").id
    u = a["commands"]
    q = a["simulated_state"]
    # Center the fork on the strongest three-second window at 3 Hz.
    windows = np.lib.stride_tricks.sliding_window_view(q[1:, j], 90)[::15]
    mag = abs(np.fft.rfft((windows - windows.mean(1, keepdims=True)) * np.hanning(90))[:, 9])
    stop = 15 * int(np.argmax(mag)) + 45
    tail = sim.observe()
    for i in range(stop):
        BottleStation._advance(sim, tail, u[i], (i + 1) / 30)
        tail = u[i]
    np.testing.assert_allclose(d.qpos, a["qpos"][stop], atol=1e-7)
    n = min(90, len(u) - stop)
    series = {"Command": np.rad2deg(u[stop : stop + n, j])}
    for mode in ["Replay", "Target frozen", "No contacts"]:
        branch = copy.copy(sim)
        branch.data = mj.MjData(m)
        mj.mj_copyData(branch.data, m, d)
        if mode == "No contacts":
            m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
        prev = tail
        y = []
        for i in range(stop, stop + n):
            goal = tail if mode == "Target frozen" else u[i]
            BottleStation._advance(branch, prev, goal, (i + 1) / 30)
            prev = goal
            y.append(branch.observe()[j])
        series[mode] = np.rad2deg(y)
    np.testing.assert_allclose(series["Replay"], np.rad2deg(q[stop + 1 : stop + 1 + n, j]), atol=1e-6)
    return stop, series


def chart(series):
    colors = ["#ffcf69", "#57caff", "#62ecc0", "#fd92c8"]
    low = np.floor(min(map(min, series.values())) / 30) * 30
    high = np.ceil(max(map(max, series.values())) / 30) * 30

    def y(v):
        return 250 - 220 * (v - low) / (high - low)

    n = len(next(iter(series.values())))

    def x(i):
        return 70 + 880 * i / n

    svg = '<svg viewBox="0 0 980 300" width="100%" fill="#d5e0ee">'
    for tick in np.arange(low, high + 1, 30):
        svg += f'<path d="M70 {y(tick)} H950" stroke="#334151"/><text x="10" y="{y(tick) + 5}">{tick:.0f}°</text>'
    for t in range(0, n // 30 + 1, max(1, n // 150)):
        svg += f'<text x="{x(t * 30) - 9}" y="280">{t}s</text>'
    legend = ""
    for (label, v), c in zip(series.items(), colors):
        points = " ".join(f"{x(i + 1):.2f},{y(val):.2f}" for i, val in enumerate(v))
        svg += f'<polyline points="{points}" fill="none" stroke="{c}" stroke-width="2"/>'
        legend += (
            f'<label style="color:{c}"><input type="checkbox" checked onchange="'
            f"this.closest('section').querySelectorAll('polyline')[{list(series).index(label)}]"
            f".style.display=this.checked?'':'none'\">{label}</label> "
        )
    return "<section>" + legend + svg + "</svg></section>"


def main(folder):
    r = json.loads((folder / "result.json").read_text())
    seed = r["seed"]
    with np.load(folder / "trace.npz") as a:
        if len(a["commands"]) < 900:
            raise ValueError("Use a recording of at least 30 s")
        stop, series = replay(seed, a)
        probes = {
            name: probe(seed, a["qpos"][900], lag, kv)
            for name, lag, kv in [
                ("Delayed · kv 0.5", 1, 0.5),
                ("Current · kv 0.5", 0, 0.5),
                ("Delayed · kv 1.0", 1, 1.0),
            ]
        }
    for name, vals in series.items():
        print(name, "first second swing", np.ptp(vals[:30]))
    rows = ""
    for name, vals in probes.items():
        swings = np.ptp(vals.reshape(5, 90), axis=1)
        rows += "<tr><td>" + name + "</td>" + "".join(f"<td>{v:.2f}°</td>" for v in swings) + "</tr>"
    page = f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>SpongeRL · Joint 4</title><style>body{{max-width:980px;margin:auto;padding:3%;
background:#101820;color:#edf4fa;font:16px/1.5 system-ui}}
a{{color:#57caff}}
label{{margin-right:12px}}
table{{width:100%;text-align:left;font-size:clamp(10px,2vw,16px)}}
td{{padding:6px 0;border-top:1px solid #334151}}
</style>
<a href="./">Rollouts</a> · <a href="ep-{r["episode"]}/cameras.mp4#t={stop / 30 - 3}">Watch episode {r["episode"]}</a>
<h1>Left joint 4 · Episode {r["episode"]}</h1>
<h2>Replay from {stop / 30:.1f} seconds</h2>
<p>All branches start at the same simulated position and velocity. The blue and pink curves closely
overlap. Toggle the labels to isolate each curve.</p>
{chart(series)}
<h2>Can delayed feedback reproduce the swing?</h2>
<p>Synthetic test with Ora and contacts disabled. Start at the 30-second pose with zero velocity. Perturb
the target by 2.29°, then track the measured joint angle using either the latest sample or one from 167
ms earlier. Other targets stay fixed. The plot shows displacement from the starting angle.</p>
{chart(probes)}
<p>Peak-to-peak travel per three-second interval</p>
<table><tr><th>Feedback</th><th>0–3 s</th><th>3–6 s</th><th>6–9 s</th><th>9–12 s</th><th>12–15 s</th></tr>
{rows}</table>
<p>This simplified controller approximates the shape of each five-command chunk. It tests a possible
mechanism. It does not reconstruct the policy’s raw actions or validate hardware gains.</p>"""
    (folder.parent / "oscillation.html").write_text(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
