"""Compare controller candidates using pre-command hardware observations."""

from pathlib import Path
import json
import sys
import numpy as np
import mujoco as mj
from scripts.real2sim.sponge import AnchoredSpongeSim


def recordings():
    for name in ("spongerl-grpo-u6-20261226-234115", "spongerl-base-20261226-235543"):
        eps = []
        for line in (Path.home() / "karma/rollouts" / name / "chunk_trace.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["ev"] == "episode":
                eps.append([])
            if r["ev"] == "tick":
                eps[-1].append(r)
        assert len(eps) == 5
        yield from enumerate(eps)


def gains(m, scale):
    for side in ("left", "right"):
        for i, (p, k) in enumerate(zip([80, 80, 80, 40, 10, 10], [5, 5, 5, 1.5, 1.5, 1.5]), 1):
            a = m.actuator(f"{side}_joint{i}")
            a.gainprm[0] = scale * p
            a.biasprm[1:3] = [-scale * p, -scale * k]


def test(scale):
    s = AnchoredSpongeSim()
    m, d = s.model, s.data
    errors = [[], []]
    for index, ep in recordings():
        s.spawn(0)
        if scale:
            gains(m, scale)
        d.mocap_pos[0] = [4, 0, 0.75]
        for i in range(4):
            d.qpos[16 + i * 7 : 18 + i * 7] = [0.78, 0.49 + 0.075 * i]
        q = np.array(ep[0]["meas"])
        q[[6, 13]] *= 0.04695
        d.qpos[:16] = q[[0, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 13]]
        mj.mj_forward(m, d)
        tail = d.qpos[s.addr].copy()
        d.ctrl[:] = tail
        timing = iter(ticks(ep))
        for k, r in enumerate(ep):
            obs = s.observe()
            obs[[6, 13]] = 1 - obs[[6, 13]]
            errors[int(index >= 3)].append(abs(obs - r["meas"]))
            if not r["i"]:
                wait = round(next(timing) * 1000 / 30)
                if wait > 0:
                    mj.mj_step(m, d, nstep=wait)
            target = np.array(r["cmd"])
            target[[6, 13]] *= 0.04695
            n = round((k + 1) * 100 / 3) - round(k * 100 / 3)
            for ctrl in np.linspace(tail, target, n + 1)[1:]:
                d.ctrl[:] = ctrl
                mj.mj_step(m, d)
            tail = target
        assert not d.warning.number.any()
    for part, e in zip(("train", "test"), errors):
        a = np.array(e)
        arm = np.degrees(np.delete(a, [6, 13], axis=1))
        print(scale, part, len(e), arm.mean(), np.percentile(arm, 95), a[:, [6, 13]].mean())


def profiles():
    """Extra ticks per request, preserving bursts and cumulative clock rounding."""
    output = []
    for index, ep in recordings():
        if index >= 3:
            continue
        output.append(ticks(ep))
    return output


def ticks(ep):
    # Measure excess time between matching positions in consecutive chunks.
    # Average over all five ticks so catch-up after a late tick isn't counted twice.
    boundaries = [i for i, r in enumerate(ep) if not r["i"]]
    prev = 0
    holds = []
    for i in boundaries:
        delta = round((ep[i]["t"] - ep[0]["t"]) * 30) - i
        holds.append(max(0, delta - prev))
        prev += holds[-1]
    return holds


if __name__ == "__main__":
    test(float(sys.argv[1]))
