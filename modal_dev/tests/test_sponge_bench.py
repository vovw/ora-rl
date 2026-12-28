"""Run with the abc-sim environment in the full real2sim workspace."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
from scripts.real2sim.sponge import MASS, SCENE, R
from scripts.real2sim.sponge_bench import V2, FREE_BOX, SUITES, BenchReward, BenchSim, aggregate


def test_schedule():
    assert [len(v) for v in SUITES.values()] == [6, 6, 3, 3, 3, 3, 3, 3]
    assert sum(left + right for pairs in SUITES.values() for left, right in pairs) == 135


@pytest.mark.parametrize("n", [4, 5, 6])
def test_last_ball_and_removal(n):
    score = BenchReward(SimpleNamespace(ids=range(n)))
    for i in range(1, n + 1):
        result = score.score([j < i for j in range(n)], i * 5)
        assert result["success"] == (i == n)
        assert result["reward"] == pytest.approx(([0.2, 0.4, 0.6, 1][i - 1] if n == 4 else i / n))
    lost = score.score([False] + [True] * (n - 1), 40)
    assert not lost["success"]
    assert score.placed_at[0] is None
    assert score.score([True] * n, 45)["success"]


@pytest.mark.parametrize("n", [4, 5, 6])
def test_physical_balls(n):
    if not (SCENE / "scene.xml").exists():
        pytest.skip("Requires calibrated scene")
    sim = type("TestSim", (BenchSim,), {"names": tuple(f"ball_{i + 1}" for i in range(n))})()
    assert sim.model.nq == (23 if FREE_BOX else 16) + 7 * n
    assert len(sim.inside()) == n
    assert (sim.model.body("bin_container").mocapid[0] >= 0) == (not FREE_BOX)
    for b in sim.ids:
        assert sim.model.body_mass[b] == pytest.approx(MASS)
        idx = np.flatnonzero((sim.model.geom_bodyid == b) & (sim.model.geom_contype != 0))
        assert len(idx) == 1
        assert sim.model.geom_size[idx[0], 0] == pytest.approx(R)


def test_mixed_counts_and_unfinished_metrics():
    assert aggregate([])["sr"] is None
    a = dict(
        success=False,
        strict_success=False,
        total=4,
        count=3,
        temporal_reward=0.55,
        placement_rate=0.75,
        arm_stop=True,
        box_touch_ticks=0,
        completion_s=None,
    )
    b = dict(
        success=True,
        strict_success=False,
        total=6,
        count=6,
        temporal_reward=None,
        placement_rate=1.0,
        arm_stop=False,
        box_touch_ticks=1,
        completion_s=38.0,
    )
    s = aggregate([a, b])
    assert (s["balls"], s["available"], s["arm_stops"]) == (9, 10, 1)
    assert (s["sr"], s["strict_sr"], s["placement_rate"], s["completion_s"], s["temporal_reward"]) == (
        0.5,
        0,
        0.875,
        38,
        0.55,
    )


def test_frozen_layouts_and_capacity():
    import json

    import mujoco as mj

    from scripts.real2sim.sponge_bench import FROZEN
    from scripts.real2sim.sponge_starts import CORNERS, MarkedStarts, inside

    if not FROZEN.exists():
        pytest.skip("Requires benchmark manifest")
    data = json.loads(FROZEN.read_text())
    rows = data["scenes"]
    assert len(rows) == len({r["seed"] for r in rows}) == len({r["id"] for r in rows}) == 30
    assert all(r["seed"] > 100 for r in rows)
    for n in (4, 5, 6):
        layouts = {r["seed"]: r for r in rows if r["total"] == n}
        sim = type("FrozenSim", (BenchSim,), {"names": tuple(f"ball_{i + 1}" for i in range(n)), "layouts": layouts})()
        mapper = MarkedStarts(sim, data["marks"])
        for seed, r in layouts.items():
            sim.spawn(seed)
            q = sim.trace_pose()
            xyz = q[23:].reshape(n, 7)[:, :3]
            uv = mapper.project(xyz)
            np.testing.assert_allclose(r["pixels"], uv)
            assert r["visible"] == sum(160 <= x < 1120 and 180 <= y < 720 for x, y in uv)
            assert inside(mapper.xy["left"], xyz[: r["left"], :2])
            assert inside(mapper.xy["right"], xyz[r["left"] :, :2])
            if r["suite"] == "A":
                assert min(mapper.crop_gap(x) for x in xyz) >= 10
            if r["suite"] == "B":
                assert r["visible"] == 3
            if r["suite"] == "E":
                assert all(0.0719 < np.linalg.norm(xyz[i] - xyz[i + 1]) <= 0.0841 for i in (0, 2))
            box = sim.data.body("bin_container")
            axes = box.xmat.reshape(3, 3)[:2, :2]
            assert inside(mapper.xy["box"], box.xpos[:2] + CORNERS @ axes.T)
            # A single layer of six physical spheres must fit through the unchanged scoring gate.
            for i, b in enumerate(sim.ids):
                joint = sim.model.body_jntadr[b]
                addr = sim.model.jnt_qposadr[joint]
                sim.data.qpos[addr : addr + 3] = (
                    box.xpos + np.r_[axes @ [(i % 3 - 1) * 0.076, (-1) ** (i // 3) * 0.04], R + 0.004]
                )
            mj.mj_forward(sim.model, sim.data)
            assert all(sim.inside())
            mj.mj_step(sim.model, sim.data, nstep=100)
            assert all(sim.inside())


def test_chunk_timing():
    from scripts.real2sim.sponge_calibrate import ticks

    ep = [{"i": i % 5, "t": (i + (3 if i >= 5 else 0) + (9 if i >= 10 else 0)) / 30} for i in range(15)]
    assert ticks(ep) == [0, 3, 9]


def test_bench_gain_and_box():
    import json
    import mujoco as mj
    from scripts.real2sim.sponge_bench import FROZEN

    row = json.loads(FROZEN.read_text())["scenes"][0]
    sim = type("Single", (BenchSim,), {"layouts": {row["seed"]: row}})()
    sim.spawn(row["seed"])
    m, d = sim.model, sim.data
    assert m.actuator("right_joint1").gainprm[0] == (48 if V2 else 40)
    box = m.body("bin_container").id
    x = d.xpos[box, 0]
    d.xfrc_applied[box, 0] = 3
    mj.mj_step(m, d, nstep=100)
    assert not d.warning.number.any()
    assert (abs(d.xpos[box, 0] - x) > .001) == FREE_BOX
