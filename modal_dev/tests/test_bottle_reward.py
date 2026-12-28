from types import SimpleNamespace

import numpy as np

from ora.sim.abc.bottle_reward import BottleReward


def test_final_dwell_rejects_flyovers_and_held_bottles():
    names = [f"bottle_{i}" for i in range(1, 5)]
    bodies = names + ["bin_container", "left_link_left_finger"]
    model = SimpleNamespace(
        nbody=len(bodies), geom_bodyid=np.arange(len(bodies)),
        body=lambda key: SimpleNamespace(name=bodies[key]) if isinstance(key, int)
        else SimpleNamespace(id=bodies.index(key)),
    )
    data = SimpleNamespace(
        time=0.0, xpos=np.zeros((6, 3)), xmat=np.tile(np.eye(3), (6, 1, 1)),
        subtree_com=np.zeros((6, 3)), contact=SimpleNamespace(geom=np.array([[5, 2], [3, 5]])),
    )
    info = dict(bottle_names=names, bottle_in_bin_mask=[True]*4, bin_top_z=0.19)
    tracker = BottleReward(model)
    data.subtree_com[1, 2] = 0.2

    def score(t):
        data.time = t
        tracker.step(data, info)
        return tracker.metrics()["reward"]

    assert score(0) == score(0.499) == 0
    assert score(0.5) == 0.2
    data.subtree_com[1, 2] = 0.1
    data.contact.geom = np.empty((0, 2), dtype=int)
    assert score(0.6) == 0.2
    assert score(1.1) == 1.0
    info["bottle_in_bin_mask"][0] = False
    assert score(1.2) == 0.6
    assert not tracker.metrics()["success"]
