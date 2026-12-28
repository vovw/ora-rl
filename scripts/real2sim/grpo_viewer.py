"""Verify and render an iteration downloaded from the Modal YAM two-bottle trainer."""

import argparse
import filecmp
import json
import shutil
import subprocess
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

from scripts.real2sim.bottle_sim import BottleSim
from scripts.real2sim.two_bottle_reward import TwoBottleReward


def verify(sim, data, min_closure):
    sim.reset()
    reward = TwoBottleReward(sim, min_closure=min_closure)
    measured = []
    for pose, inside in zip(data["qpos"][1:], data["inside"], strict=True):
        sim.data.qpos[:] = pose
        mj.mj_forward(sim.model, sim.data)
        np.testing.assert_array_equal(sim.inside(), inside)
        measured.append(reward.step()["reward"])
    np.testing.assert_allclose(data["rewards"], measured)


def build(root):
    sim = BottleSim(Path("ora_sim/ora_eval_scene"))
    rows = []
    for stage in ("rollout", "eval"):
        summary = root / f"{stage}_summary.json"
        if not summary.exists():
            continue
        for ep in json.loads(summary.read_text())["episodes"]:
            metrics = ep["metrics"]
            name = f"{stage}-{ep['ep_idx'] + 1:02d}"
            film = root / name
            label = "Evaluation" if stage == "eval" else f"Training {ep['ep_idx'] + 1}"
            if not metrics.get("trace"):
                continue
            film.mkdir(exist_ok=True)
            trace = root / "traces" / Path(metrics["trace"]).name
            with np.load(trace) as data:
                verify(sim, data, metrics.get("min_closure", 0.0))
                rewards = data["rewards"]
                assert len(rewards) == 5 * ep["num_chunks"]
                np.testing.assert_allclose(rewards[-1], ep["reward"])
                assert np.isfinite(rewards).all() and rewards.min() >= 0 and rewards.max() <= 1
            cached = film / "trace.npz"
            if not (cached.exists() and (film / "ora.mp4").exists() and filecmp.cmp(trace, cached, shallow=False)):
                shutil.copyfile(trace, cached)
                subprocess.run([sys.executable, "-m", "scripts.real2sim.ora_video", str(film)], check=True)
            rows.append(
                dict(
                    label=label,
                    video=f"{name}/ora.mp4",
                    seed=ep["seed"],
                    rewards=rewards.tolist(),
                    maroon=metrics["maroon"],
                    orange=metrics["orange"],
                    settled=metrics["settled_bottles"],
                    seconds=metrics["sim_seconds"],
                )
            )
    if not rows:
        raise ValueError("No YAM trajectories found")
    stats = {"Training clips": len(rows), "Update": "Pending"}
    if (root / "grpo_metrics.json").exists():
        metrics = json.loads((root / "grpo_metrics.json").read_text())
        stats = {
            "Active episodes": metrics["active_episodes"],
            "Gradient norm": metrics["grad_norm"],
            "Changed tensors": metrics.get("changed_tensors", "—"),
            "Update VRAM": f"{metrics['peak_vram_gb']} GB",
        }
    html = Path(__file__).with_name("grpo_viewer.html").read_text()
    if any(
        ep["metrics"].get("min_closure") for ep in json.loads((root / "rollout_summary.json").read_text())["episodes"]
    ):
        html = html.replace("Smoke test", root.name).replace(
            "a different scene seed and a shorter time limit", "held-out scenes and a 45-second limit"
        )
    (root / "index.html").write_text(html.replace("/*DATA*/", json.dumps(dict(episodes=rows, stats=stats))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root)
