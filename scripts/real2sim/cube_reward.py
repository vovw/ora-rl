"""Ascending-letter stack task. Sample once per 30 Hz control tick."""

import numpy as np

TASK = "yam_cube_stack"
PROMPT = (
    "Stack the three lettered cubes into one tower in ascending alphabetical order, "
    "from the earliest letter at the bottom to the latest letter on top. "
    "Place one cube at a time, release it gently, and move your hand clear."
)


class CubeReward:
    min_closure = 0.05

    def __init__(self, sim):
        self.sim = sim
        self.best = np.zeros(2)
        self.grip = np.zeros((2, 2), dtype=int)
        self.ticks = 0
        self.tips = [
            {sim.model.body(arm + "_tip_" + side).id for side in ("left", "right")} for arm in ("left", "right")
        ]

    def step(self):
        sim = self.sim
        d = sim.data
        pair, tower = sim.inside()
        stable = all(
            np.linalg.norm(d.body(n).cvel[3:]) < 0.02 and np.linalg.norm(d.body(n).cvel[:3]) < 0.5 for n in sim.names
        )
        self.ticks = self.ticks + 1 if tower and stable else 0
        success = self.ticks >= 30
        contacts = sim.model.geom_bodyid[d.contact.geom]
        closure = sim.observe()[[6, 13]]
        # Reward progress only for the next cube in alphabetical order.
        for i in range(2):
            if i and not pair:
                self.grip[i] = 0
                continue
            lower, obj = [d.body(n) for n in sim.names[i : i + 2]]
            touching = set(contacts[np.any(contacts == obj.id, axis=1)].flat)
            reach = min(np.linalg.norm(d.site("tcp_" + side).xpos - obj.xpos) for side in ("left", "right"))
            value = 0.04 * np.clip(1 - reach / 0.15, 0, 1)
            for j, tips in enumerate(self.tips):
                held = tips <= touching and closure[j] > self.min_closure
                self.grip[i, j] = self.grip[i, j] + 1 if held else 0
            if self.grip[i].max() >= 3:
                lift = np.clip((obj.xpos[2] - 0.75 - sim.edge / 2) / sim.edge, 0, 1)
                align = np.clip(1 - np.linalg.norm(obj.xpos[:2] - lower.xpos[:2]) / 0.16, 0, 1)
                value = 0.10 + 0.12 * lift + 0.13 * lift * align
            self.best[i] = max(value, self.best[i])
        first = 0.45 if pair else float(self.best[0])
        second = (0.55 if success else 0.40 if tower else float(self.best[1])) if pair else 0.0
        return dict(
            reward=round(first + second, 6),
            success=success,
            credit=[first, second],
            bottom_pair=pair,
            full_stack=tower,
            stable_ticks=self.ticks,
            order="".join(sim.letters),
        )
