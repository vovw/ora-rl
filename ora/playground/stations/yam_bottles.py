"""Offline station for the calibrated tabletop, using post-chunk observations."""

import os
import uuid
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from ora.playground.stations.yam_real import RIGS, make_kinematics
from scripts.real2sim.bottle_sim import BottleSim
from scripts.real2sim.ora_eval import optics
from scripts.real2sim.two_bottle_reward import TASK, TwoBottleReward


class BottleStation:
    name = "YAM two-bottle sim"

    task_id = TASK
    scene = "ora_eval_scene"
    simulation = BottleSim
    scorer = TwoBottleReward
    credit_names = ("maroon", "orange")
    prompt = "Stand both bottles upright in the cardboard box, one at a time."

    def __init__(self, args):
        root = Path(__file__).resolve().parents[3] / "ora_sim" / self.scene
        self.sim = self.simulation(root)
        self.maps = optics(root / "lenses.json")
        self.top = mj.Renderer(self.sim.model, height=720, width=1280)
        self.wrist = mj.Renderer(self.sim.model, height=360, width=640)
        self.reset(args.seed, args.task)

    def reset(self, seed, task, variant=None):
        if task and task != self.task_id:
            raise ValueError(task)
        self.seed = int(seed or 0)
        self.sim.reset()
        d = self.sim.data
        self.randomize(d)
        self.kin = make_kinematics(RIGS["yam_box"])
        self.tail, self.previous = self.joints(), None
        self.reward = self.scorer(self.sim)
        self.metrics = dict(reward=0.0, success=False)
        if self.task_id == TASK:
            self.metrics["settled_bottles"] = 0
        self.poses, self.commands, self.actions, self.inside, self.rewards = [d.qpos.copy()], [], [], [], []
        self.trace = None
        if os.environ.get("ORA_BOTTLE_TRACES"):
            folder = Path(os.environ["ORA_BOTTLE_TRACES"])
            folder.mkdir(parents=True, exist_ok=True)
            self.trace = folder / f"seed-{self.seed}-{uuid.uuid4().hex[:10]}.npz"
        return self.describe()

    def randomize(self, d):
        # Zero reproduces the measured starting scene. Other seeds perturb XY and box yaw.
        if self.seed:
            rng = np.random.default_rng(self.seed)
            for name, delta in (("bottle_1_joint", 0.02), ("bottle_2_joint", 0.02), ("bin_joint", 0.01)):
                d.joint(name).qpos[:2] += rng.uniform(-delta, delta, 2)
            q = d.joint("bin_joint").qpos[3:]
            phi = np.arctan2(q[3], q[0]) + np.deg2rad(rng.uniform(-3, 3)) / 2
            q[:] = [np.cos(phi), 0, 0, np.sin(phi)]
            mj.mj_forward(self.sim.model, d)

    def describe(self):
        return dict(
            task=self.task_id,
            seed=self.seed,
            prompt=self.prompt,
            gripper="linear",
            shapes=[(540, 960, 3), (360, 640, 3), (360, 640, 3)],
            state_dim=20,
        )

    def joints(self):
        return self.sim.observe()

    def views(self):
        self.top.update_scene(self.sim.data, camera="top")
        images = [self.top.render()[180:, 160:1120].copy()]
        for camera, uv in zip(("left", "right"), self.maps, strict=True):
            self.wrist.update_scene(self.sim.data, camera=camera)
            images.append(cv2.remap(self.wrist.render(), uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        return images

    def capture(self):
        q = self.joints()
        self.anchor = np.asarray(self.kin.encode(q), np.float32)
        return dict(images=self.views(), state=self.anchor, q=q, metrics=self.metrics)

    @staticmethod
    def _advance(sim, tail, goal, stop, check=None):
        m, d = sim.model, sim.data
        start = d.time
        while d.time + 0.0005 < stop:
            frac = min(1.0, (d.time + 0.001 - start) / (stop - start))
            sim.command(tail + (goal - tail) * frac)
            mj.mj_step(m, d)
            if d.warning.number.any():
                raise RuntimeError("MuJoCo solver warning")
            if check:
                # mj_step leaves geom transforms at the pre-integration pose.
                check(d)
        mj.mj_forward(m, d)
        if check:
            check(d)

    def execute(self, actions, anchor, on_tick, speed=1.0):
        if actions.shape != (5, 20) or not np.isfinite(actions).all():
            raise ValueError("Expected five finite 20D actions")
        d = self.sim.data
        state = self.anchor if anchor is None else anchor
        knots, stationary = self.kin.plan(actions, state.astype(float), self.tail, self.previous)
        if self.task_id == "yam_sponge" and os.environ.get("ORA_SPONGE_STARTS"):
            from scripts.real2sim.sponge_infer import limited_plan

            previous = self.tail if self.previous is None else self.previous
            knots = limited_plan(self.tail, previous, np.asarray(knots), stationary, self.sim.model.actuator_ctrlrange)
        if getattr(self, "check_plan", None):
            self.check_plan(knots)
        self.actions.append(actions)
        for goal in knots:
            self._advance(self.sim, self.tail, goal, (len(self.commands) + 1) / 30)
            self.previous, self.tail = self.tail, goal.copy()
            self.poses.append(d.qpos.copy())
            self.commands.append(goal.copy())
            self.inside.append(self.sim.inside())
            self.metrics = self.reward.step()
            self.rewards.append(self.metrics["reward"])
        self.metrics.update(
            min_closure=self.reward.min_closure,
            **dict(zip(self.credit_names, self.metrics["credit"], strict=True)),
            peak_reward=max(self.rewards),
            sim_seconds=round(d.time, 3),
        )
        if self.trace:
            self.metrics["trace"] = self.trace.name
            np.savez(
                self.trace,
                qpos=self.poses,
                commands=self.commands,
                actions=self.actions,
                inside=self.inside,
                rewards=self.rewards,
            )
        return self.metrics

    def close(self):
        self.top.close()
        self.wrist.close()


def make(args):
    return BottleStation(args)
