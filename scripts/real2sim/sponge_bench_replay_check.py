"""Recompute benchmark containment from geometry and contacts, independent of logged labels."""

import json

import numpy as np

from ora.playground.stations.yam_bottles import BottleStation
from scripts.real2sim.sponge import R
from scripts.real2sim.sponge_bench import MODELS, OUT, BenchSim, manifest


def audit():
    rows, _ = manifest()
    results = {m: json.loads((OUT / m / "results.json").read_text()) for m in MODELS}
    pairs = min(map(len, results.values()))
    for n in (4, 5, 6):
        group = {r["seed"]: r for r in rows[:pairs] if r["total"] == n}
        if not group:
            continue
        sim = type("Audit", (BenchSim,), dict(names=tuple(f"ball_{i + 1}" for i in range(n)), layouts=group))()
        m, d = sim.model, sim.data
        for row in group.values():
            for model, rs in results.items():
                r = rs[row["episode"] - 1]
                assert r["layout"] == row
                sim.spawn(row["seed"])
                prev = sim.observe()
                with np.load(OUT / model / f"ep-{row['episode']}" / "trace.npz", allow_pickle=False) as archive:
                    a = {k: archive[k] for k in ("qpos", "commands", "inside", "reward")}
                np.testing.assert_allclose(sim.trace_pose(), a["qpos"][0], atol=1e-10, rtol=0)
                box = d.body("bin_container")
                placed = [None] * n
                ticks = hands = 0
                for i, goal in enumerate(a["commands"], 1):
                    BottleStation._advance(sim, prev, goal, i / 30)
                    prev = goal
                    assert np.max(abs(sim.trace_pose() - a["qpos"][i])) < 1e-8
                    pts = (d.xpos[sim.ids] - box.xpos) @ box.xmat.reshape(3, 3)
                    ok = (
                        (np.abs(pts[:, 0]) <= 0.124 - R)
                        & (np.abs(pts[:, 1]) <= 0.0875 - R)
                        & (pts[:, 2] >= 0.0015 + R)
                        & (pts[:, 2] <= 0.130 - R)
                    )
                    ok &= box.xmat[8] > 0.95
                    touch = False
                    sides = set()
                    for b, c in m.geom_bodyid[d.contact.geom]:
                        if c in sim.robot:
                            b, c = c, b
                        if b not in sim.robot:
                            continue
                        if c == box.id:
                            touch = True
                        if c in sim.ids:
                            ok[sim.ids.index(c)] = False
                            sides.add(m.body(b).name.split("_")[0])
                    ticks += touch
                    hands += len(sides) == 2
                    assert np.array_equal(ok, a["inside"][i - 1])
                    placed = [(t or d.time) if x else None for t, x in zip(placed, ok)]
                    arrivals = sorted(t for t in placed if t is not None)
                    if n == 4:
                        reward = sum(0.20 if t <= 15 * j + 1e-8 else 0.15 for j, t in enumerate(arrivals, 1)) + 0.20 * (
                            len(arrivals) == 4
                        )
                    else:
                        reward = len(arrivals) / n
                    assert abs(reward - a["reward"][i - 1]) < 1e-7
                assert ticks == r["box_touch_ticks"] and hands == r["both_hands_ticks"]
                assert all(placed) == r["success"] and sum(bool(x) for x in placed) == r["count"]
                print(model, row["id"], r["frames"], r["count"], r["success"], flush=True)
    print("Verified pairs", pairs, flush=True)


if __name__ == "__main__":
    audit()
