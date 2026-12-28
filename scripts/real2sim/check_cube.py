"""Offline reward and randomized layout checks. No policy or hardware connections."""

from itertools import permutations
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from ora.playground.stations.yam_cube_stack import TASK, make
from scripts.real2sim.cube_reward import CubeReward
from scripts.real2sim.cube_stack import TABLE, CubeSim


def check():
    s = CubeSim()
    m, d = s.model, s.data
    seen = set()
    for seed in range(64):
        s.reset()
        s.spawn(seed)
        names = list(s.names)
        seen.add(tuple(names))
        letters = [m.material(int(m.geom(name).matid[0])).name[-1] for name in names]
        assert letters == sorted(set(letters)) == s.letters
        mj.mj_step(m, d, nstep=150)
        assert not d.warning.number.any() and not any(s.inside())
        if seed >= 6:
            continue
        for order in permutations(names):
            s.reset()
            s.spawn(seed)
            for i, n in enumerate(order):
                d.joint(n).qpos[:] = [0.52, 0, TABLE + s.edge * (i + 0.5) + 0.0001 * (i + 1), 1, 0, 0, 0]
            mj.mj_step(m, d, nstep=300)
            score = CubeReward(s)
            for tick in range(30):
                mj.mj_step(m, d, nstep=33)
                result = score.step()
                assert result["success"] == (tick == 29 and list(order) == names), (seed, order, tick, result)
            if result["success"]:
                d.joint(names[2]).qpos[0] += 0.11
                mj.mj_forward(m, d)
                assert score.step()["reward"] == 0.45
    assert len(seen) == 6
    print("64 stable layouts, all six permutations, 36 stack checks and removal passed.")
    st = make(SimpleNamespace(task=TASK, seed=0))
    try:
        obs = st.capture()
        assert obs["state"].shape == (20,) and [im.shape for im in obs["images"]] == st.describe()["shapes"]
        a = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 0], (5, 2)).astype("f")
        assert st.execute(a, None, None)["reward"] == 0
        print("Station camera and control test passed.")
    finally:
        st.close()


if __name__ == "__main__":
    check()
