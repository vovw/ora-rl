"""Offline checks for the YAM SpongeRL task. No devices, policy or network."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import mujoco as mj
import numpy as np

from ora.playground.stations.yam_sponge import TASK, make
from ora.robot.protocol import encode_jpeg_rgb
from scripts.real2sim import sponge_infer
from scripts.real2sim.sponge import NAMES, AnchoredSpongeSim, R, SpongeSim
from scripts.real2sim.sponge_infer import IdleMonitor
from scripts.real2sim.sponge_reward import SpongeReward


def check_fingertips(sim):
    m, d = sim.model, sim.data
    ball = m.geom("ball_1").id
    for arm in ("left", "right"):
        for jaw in ("left", "right"):
            name = f"{arm}_tip_{jaw}"
            b = d.body(name)
            ids = np.flatnonzero(m.geom_bodyid == b.id)
            colliders = [i for i in ids if m.geom_contype[i] or m.geom_conaffinity[i]]
            assert colliders and all(m.geom_rgba[i, 3] == 0 for i in colliders)
            assert all(m.geom_margin[i] == 0 and m.geom_gap[i] == 0 for i in colliders)

            def probe(local):
                d.joint("ball_1_joint").qpos[:3] = b.xpos + b.xmat.reshape(3, 3) @ local
                mj.mj_forward(m, d)
                return min(mj.mj_geomDistance(m, d, i, ball, 0.1, None) for i in colliders)

            # Original episode 4, tick 122. The one-piece hull reported penetration here.
            local, expected = (
                ([0.00100098, 0.00869845, -0.069607], 0.019562)
                if jaw == "left"
                else ([-0.04698522, 0.00312247, -0.069607], 0.008014)
            )
            np.testing.assert_allclose(probe(local), expected, atol=0.0001)
            sign = 1 if jaw == "left" else -1
            for offset in (0.0001, -0.0001):
                gap = probe([sign * 0.024, sign * (-0.044543 + R + offset), -0.082])
                np.testing.assert_allclose(gap, offset, atol=1e-5)
                assert any(ball in c.geom and m.geom(name + "_pad").id in c.geom for c in d.contact) == (offset < 0)
    print("All four open-frame and pad boundary checks passed")


def check_recovery():
    monitor = IdleMonitor()
    inside = [False] * 4
    for i in range(100):
        tips = np.zeros((2, 3))
        tips[1, 0] = 0.1 * (i % 2)
        assert not monitor.update(tips, inside)
    tips = np.zeros((2, 3))
    for i in range(36):
        assert not monitor.update(tips, [True, False, False, False])
    assert monitor.update(tips, [True, False, False, False])
    monitor.refresh()
    for _ in range(36):
        assert not monitor.update(tips, [True, False, False, False])
    assert monitor.update(tips, [True, False, False, False])
    monitor.refresh()
    for _ in range(60):
        assert not monitor.update(tips, [True, False, False, False])
    for _ in range(40):
        assert not monitor.update(tips, [False] * 4)
    for _ in range(40):
        assert not monitor.update(tips, [True, False, False, False])
    for _ in range(36):
        assert not monitor.update(tips, [True, True, False, False])
    assert monitor.update(tips, [True, True, False, False])
    for i in range(40):
        assert not monitor.update(tips, [True] * 4)
    print("Idle detection, moving arm, changed occupancy and completion passed")


def check_early_done():
    """An immediate false completion can retry twice without advancing or resetting physics."""
    st = make(SimpleNamespace(task=TASK, seed=0, fixed_box=True))
    health = {"trials": 0, "requests": 0}

    def request(path, payload=None):
        if path == "/reset":
            health["requests"] = 0
        elif path == "/act":
            health["trials"] += 1
            health["requests"] = 1
            return dict(execution="client_pipelined", observation_seq=payload["observation_seq"], done=True)
        else:
            assert path == "/health"
        return health.copy()

    try:
        with TemporaryDirectory() as folder, patch.object(sponge_infer, "request", request):
            r = sponge_infer.episode(st, 1, Path(folder), stabilize=True, seconds=1, recover=True)
            assert r["frames"] == 0 and r["stop"] == "policy_done"
            assert [ev["reason"] for ev in r["recoveries"]] == ["premature_done"] * 2
            assert health["trials"] == 3
    finally:
        st.close()


def check():
    check_early_done()
    check_recovery()
    fixed = AnchoredSpongeSim()
    sim = SpongeSim()
    m, d = sim.model, sim.data
    check_fingertips(sim)
    for seed in range(100):
        sim.spawn(seed)
        fixed.spawn(seed)
        np.testing.assert_allclose(fixed.trace_pose(), d.qpos, atol=1e-8)
        start = d.qpos.copy()
        mj.mj_step(m, d, 250)
        assert not d.warning.number.any() and not any(sim.inside())
        assert np.max(abs(d.xpos[sim.ids, 2] - 0.75 - R)) < 0.001
        sim.spawn(seed)
        np.testing.assert_array_equal(d.qpos, start)
    for scene in (sim, fixed):
        check_drops(scene)
    check_station()


def check_drops(sim):
    m, d = sim.model, sim.data
    for seed in range(5):
        sim.spawn(seed)
        reward = SpongeReward(sim)
        assert reward.step()["reward"] == 0
        box = d.body("bin_container")
        rot = box.xmat.reshape(3, 3).copy()
        ref = box.xpos.copy()
        for i, expected in enumerate((0.2, 0.4, 0.6, 1.0)):
            p = d.joint(NAMES[i] + "_joint").qpos
            p[:3] = ref + rot @ [0.047 * (1 if i < 2 else -1), 0.04 * (-1) ** i, 0.18]
            mj.mj_forward(m, d)
            assert sum(sim.inside()) == i
            mj.mj_step(m, d, 500)
            if isinstance(sim, AnchoredSpongeSim):
                np.testing.assert_array_equal(box.xpos, ref)
                np.testing.assert_array_equal(box.xmat.reshape(3, 3), rot)
            result = reward.step()
            assert result["reward"] == expected and result["success"] == (i == 3), result
        p[:3] = ref + rot @ [0.115, 0, 0.04]
        mj.mj_forward(m, d)
        assert reward.step()["reward"] == 0.6
        p[:3] = ref + rot @ [0, 0, -0.04]
        mj.mj_forward(m, d)
        assert reward.step()["reward"] == 0.6
    print(type(sim).__name__, "Four-ball drop tests, rim, outside, removal and completion passed")


def check_station():
    sim = SpongeSim()
    st = make(SimpleNamespace(task=TASK, seed=0))
    try:
        for seed in range(5):
            st.reset(seed, TASK)
            obs = st.capture()
            raw = st.karma_observation()
            assert raw["state"].shape == (14,) and obs["state"].shape == (20,)
            np.testing.assert_allclose(raw["state"], sim.starts[seed]["home"], atol=1e-6)
            assert [v.shape for v in obs["images"]] == st.describe()["shapes"]
            assert all(encode_jpeg_rgb(img, 85) for img in obs["images"])
            act = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 0], (5, 2)).astype("f")
            result = st.execute(act, None, None)
            assert result["reward"] == 0 and len(st.commands) == 5 and not st.stopped
        print("All five recorded homes, camera shapes, JPEG, state, action chunk and clearance preflight passed")
    finally:
        st.close()


if __name__ == "__main__":
    check()
