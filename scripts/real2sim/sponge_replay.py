"""Standalone desktop/headless MuJoCo replay. Never connects to a robot."""

import argparse
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from scripts.real2sim.sponge import ROOT, SpongeSim
from scripts.real2sim.sponge_reward import SpongeReward


def run(seed, headless, commands):
    sim = SpongeSim()
    sim.spawn(seed)
    score = SpongeReward(sim)
    viewer = None
    if not headless:
        import mujoco.viewer as mv

        viewer = mv.launch_passive(sim.model, sim.data)
        viewer.cam.type = mj.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = sim.model.cam("top").id
    try:
        start = time.monotonic()
        last = None
        if commands:
            moves = np.load(commands)["commands"]
        else:
            moves = [sim.observe()] * 30
        for k, cmd in enumerate(moves):
            if viewer and not viewer.is_running():
                return
            sim.command(cmd)
            mj.mj_step(sim.model, sim.data, nstep=(33, 34, 33)[k % 3])
            mj.mj_forward(sim.model, sim.data)
            metrics = score.step()
            if metrics["balls_inside"] != last:
                print(f"{sim.data.time:.2f}s", metrics)
                last = metrics["balls_inside"]
            if viewer:
                viewer.sync()
                time.sleep(max(0.0, start + sim.data.time - time.monotonic()))
        while viewer and viewer.is_running():
            viewer.sync()
            time.sleep(0.03)
        return metrics
    finally:
        if viewer:
            viewer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--commands", type=Path)
    p.add_argument("--recorded", action="store_true", help="Replay the recorded commands paired with this seed (0–4)")
    a = p.parse_args()
    if a.recorded:
        if a.seed not in range(5):
            p.error("Recorded seeds are 0–4")
        a.commands = ROOT / "outputs" / "sponge" / f"ep-{a.seed + 1}" / "trace.npz"
    run(a.seed, a.headless, a.commands)
