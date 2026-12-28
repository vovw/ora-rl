"""Exercise one physical uncap and sequential placement with nominal joint proposals."""

from types import SimpleNamespace

import numpy as np

from ora_sim.ora_uncap_scene.clearance import ArmGuard
from scripts.real2sim.uncap_demo import TASK, plan
from scripts.real2sim.uncap_sequence import SequencedStation


def check(st):
    trajectory = plan()
    guard = ArmGuard(st.sim.model)
    indices = [0, 0]
    modes = []

    def step(q):
        st._advance(st.sim, st.tail, q, (len(st.commands) + 1) / 30, guard.check)
        st.previous, st.tail = st.tail, q.copy()
        st.commands.append(q)
        return st.reward.step()

    for _ in range(88):
        knots = np.array([np.r_[trajectory[indices[0] + k][:7], trajectory[indices[1] + k][7:]] for k in range(5)])
        st.check_plan(knots)
        if not modes or modes[-1] != st.mode:
            modes.append(st.mode)
        if st.mode == "both" and max(indices) > 250:
            break
        if st.mode == "second":
            assert st.tcp(st.first)[2] >= 0.888
        for j in (0, 1):
            if st.mode == "both" or (st.mode == "place" and st.first == j) or (st.mode == "second" and st.second == j):
                indices[j] += 5
            elif st.mode != "lift" or j == st.second:
                assert np.all(knots[:, 7 * j : 7 * j + 7] == st.tail[7 * j : 7 * j + 7])
        for q in knots:
            step(q)
    for _ in range(65):
        metrics = step(st.tail)
    assert modes == ["both", "place", "lift", "second", "both"], modes
    assert metrics["pairs"]["middle"]["success"]
    print(modes, "minimum gap (mm)", guard.minimum * 1000)


if __name__ == "__main__":
    station = SequencedStation(SimpleNamespace(seed=0, task=TASK))
    try:
        check(station)
    finally:
        station.close()
