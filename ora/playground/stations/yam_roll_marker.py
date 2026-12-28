"""Two-arm roll insertion station for Ora GRPO, using the YAM post-action camera path."""

import mujoco as mj
import numpy as np
from ora.playground.stations.yam_bottles import BottleStation
from scripts.real2sim.roll_marker import RollMarkerSim, PROMPT
from scripts.real2sim.roll_reward import TASK, RollReward


class RollStation(BottleStation):
    name = "YAM roll and marker"
    task_id = TASK
    scene = "ora_roll_scene"
    simulation = RollMarkerSim
    scorer = RollReward
    credit_names = ("roll_credit", "marker_credit")
    prompt = PROMPT

    def randomize(self, d):
        if self.seed:
            rng = np.random.default_rng(self.seed)
            for name in ("roll_joint", "marker_joint"):
                pose = d.joint(name).qpos
                pose[:2] += rng.uniform(-0.025, 0.025, 2)
                yaw = np.deg2rad(rng.uniform(-12, 12)) / 2
                mj.mju_mulQuat(pose[3:], np.array([np.cos(yaw), 0, 0, np.sin(yaw)]), pose[3:].copy())
            mj.mj_forward(self.sim.model, d)


def make(args):
    return RollStation(args)
