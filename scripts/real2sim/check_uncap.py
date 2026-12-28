"""Offline regression tests. Run with the abc-sim Python and MUJOCO_GL=egl."""

from types import SimpleNamespace

import mujoco as mj
import numpy as np

from ora.playground.stations.yam_uncap_sort import TASK, make
from scripts.real2sim.uncap_demo import demo
from scripts.real2sim.uncap_reward import UncapReward
from scripts.real2sim.uncap_sort import PREFIXES, TRAYS, UncapSim


def check_physics():
    s = UncapSim()
    m, d = s.model, s.data
    for seed in range(32):
        s.reset()
        s.spawn(seed)
        for color, xyz in zip(("red", "black"), TRAYS, strict=True):
            tray = d.body(color + "_tray")
            assert np.allclose(tray.xpos, xyz) and np.allclose(tray.xmat, np.eye(3).ravel())
        mj.mj_step(m, d, nstep=30000 if seed == 0 else 500)
        assert not d.warning.number.any()
        assert s.inside() == [False] * 6
        for prefix in PREFIXES:
            gap, out = s.removal(prefix)
            assert abs(gap) < 0.001 and not out, (seed, prefix, gap)
            axis = d.body(prefix + "marker").xmat.reshape(3, 3)[:, 2].copy()
            for name, sign in (("cap", 1), ("marker", -1)):
                d.body(prefix + name).xfrc_applied[:3] = sign * 0.5 * axis
        reward = UncapReward(s)
        for _ in range(10):
            mj.mj_step(m, d, nstep=33)
            score = reward.step()
            assert score["reward"] == 0
            if all(stage["separated"] for stage in score["pairs"].values()):
                break
        assert all(stage["separated"] for stage in score["pairs"].values()) and not d.warning.number.any(), (
            seed,
            score,
        )
    print("32 layouts held at rest and opened under opposing 0.5 N loads. No unearned credit.")
    for swapped in (True, False):
        s.reset()
        for i, name in enumerate(("cap", "marker")):
            d.joint(name + "_joint").qpos[:3] = TRAYS[i ^ swapped] + [0, 0, 0.015]
            d.joint(name + "_joint").qpos[3:] = [2**-0.5, 0, 2**-0.5, 0]
        mj.mj_step(m, d, nstep=600)
        assert s.inside() == [not swapped] * 2 + [False] * 4
        rw = UncapReward(s)
        for _ in range(35):
            assert rw.step()["reward"] == 0
    print("Swapped trays rejected. Placement without a two-arm pull earns zero.")


if __name__ == "__main__":
    check_physics()
    st = make(SimpleNamespace(seed=0, task=TASK))
    try:
        desc = st.reset(12, TASK)
        obs = st.capture()
        assert [im.shape for im in obs["images"]] == desc["shapes"]
        assert obs["state"].shape == (20,)
        actions = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 0], (5, 2)).astype("f")
        assert st.execute(actions, None, None)["reward"] == 0
        print("Three cameras, state and action chunk OK")
        # Regression: the old inward approach would put the wrist cameras too close.
        st.reset(0, TASK)
        st.tail = np.array(
            [
                -0.33222,
                1.75661,
                1.47106,
                -0.86795,
                0.42854,
                0.91462,
                0.37983,
                0.33156,
                1.74201,
                1.48947,
                -0.89282,
                -0.45825,
                -0.89865,
                0.37974,
            ]
        )
        target = np.array(
            [
                -0.36797,
                2.00271,
                1.5758,
                -0.90259,
                0.55489,
                1.13380,
                0.45,
                0.36803,
                2.00242,
                1.57538,
                -0.90242,
                -0.55487,
                -1.13373,
                0.45,
            ]
        )
        st.sim.command(st.tail)
        d = st.sim.data
        d.qpos[st.sim.addr] = d.ctrl
        d.qpos[[7, 15]] = d.qpos[[6, 14]]
        mj.mj_forward(st.sim.model, d)
        st.guard.check(d)
        start = d.qpos.copy()
        st.kin = SimpleNamespace(plan=lambda *args: ([target] * 5, None))
        result = st.execute(actions, obs["state"], None)
        assert result["arm_clearance_stop"] and not st.commands and d.time == 0 and np.array_equal(start, d.qpos)
        print("Rejected entire chunk before motion:", result["blocked_pair"])
        demo(st)
        # Dislodging one of the six pieces must revoke success.
        d = st.sim.data
        d.joint("near_cap_joint").qpos[:3] = [0.52, 0, 0.83]
        mj.mj_forward(st.sim.model, d)
        result = st.reward.step()
        assert not result["success"] and result["sorted_markers"] == 2 and result["reward"] < 1
        print("Removing one cap revokes success.")
    finally:
        st.close()
