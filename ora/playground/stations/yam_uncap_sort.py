"""Offline uncap-and-sort adapter for the YAM action and camera pipeline."""

import copy

import mujoco as mj

from ora.playground.stations.yam_bottles import BottleStation
from ora_sim.ora_uncap_scene.clearance import ArmClearance, ArmGuard
from scripts.real2sim.uncap_reward import TASK, UncapReward
from scripts.real2sim.uncap_sort import PROMPT, UncapSim


class UncapStation(BottleStation):
    name = "YAM uncap and sort"
    task_id = TASK
    scene = "ora_uncap_scene"
    simulation = UncapSim
    scorer = UncapReward
    credit_names = ("cap_credit", "barrel_credit")
    prompt = PROMPT

    def randomize(self, d):
        self.sim.spawn(self.seed)
        self.guard = ArmGuard(self.sim.model)
        self.shadow = copy.copy(self.sim)
        self.shadow.data = mj.MjData(self.sim.model)
        self.stopped = False

    def check_plan(self, knots):
        # Roll the entire action chunk forward on a copy before committing any movement.
        mj.mj_copyData(self.shadow.data, self.sim.model, self.sim.data)
        tail = self.tail
        for tick, goal in enumerate(knots, len(self.commands) + 1):
            self._advance(self.shadow, tail, goal, tick / 30, self.guard.check)
            tail = goal

    def execute(self, actions, anchor, on_tick, speed=1.0):
        if self.stopped:
            return self.metrics
        try:
            return super().execute(actions, anchor, on_tick, speed)
        except ArmClearance as exc:
            self.stopped = True
            self.metrics = dict(
                self.metrics, arm_clearance_stop=True, blocked_pair=str(exc), sim_seconds=round(self.sim.data.time, 3)
            )
            return self.metrics


def make(args):
    return UncapStation(args)
