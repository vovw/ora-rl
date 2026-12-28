"""Run locally with python -m scripts.real2sim.smoke_reward [suite-dir ...]."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from scripts.real2sim.bottle_sim import BottleSim
from scripts.real2sim.two_bottle_reward import TwoBottleReward


def check(metrics):
    assert all(x in (0, 0.02, 0.05, 0.08, 0.12, 0.30, 0.40) for x in metrics["credit"])
    score = sum(metrics["credit"]) + 0.20 * metrics["success"]
    assert 0 <= metrics["reward"] <= 1 and np.isclose(score, metrics["reward"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", nargs="*", type=Path)
    args = parser.parse_args()
    sim = BottleSim()
    reward = TwoBottleReward(sim)
    for _ in range(60):
        sim.step(sim.observe())
        assert reward.step()["reward"] == 0
    sim.reset()
    reward = TwoBottleReward(sim)
    for _ in sim.replay():
        metrics = reward.step()
        check(metrics)
        for frames, value in zip(reward.dwell, metrics["credit"], strict=True):
            if frames:
                assert value == (0.40 if frames >= 30 else 0.30)
    assert metrics["success"] and metrics["reward"] == 1 and not sim.data.warning.number.any()
    print("PASS idle 0.00, scripted completion 1.00")
    for suite in args.suites:
        paths = sorted(suite.glob("ep-*/trace.npz"))
        if not paths:
            raise FileNotFoundError(suite)
        for path in paths:
            sim.reset()
            reward = TwoBottleReward(sim)
            scores = []
            with np.load(path) as trace:
                for pose, expected in zip(trace["qpos"][1:], trace["inside"], strict=True):
                    sim.data.qpos[:] = pose
                    mj.mj_forward(sim.model, sim.data)
                    assert np.array_equal(sim.inside(), expected)
                    metrics = reward.step()
                    check(metrics)
                    scores.append(metrics["reward"])
            print(suite.name, path.parent.name, "peak", max(scores), "final", scores[-1], metrics["credit"])


if __name__ == "__main__":
    main()
