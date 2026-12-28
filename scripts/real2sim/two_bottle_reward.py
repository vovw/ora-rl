"""Candidate training reward. Construct at reset and sample once per 30 Hz action."""

import numpy as np

TASK = "yam_two_bottles"


class TwoBottleReward:
    def __init__(self, sim, *, min_closure=0.05):
        self.min_closure = min_closure
        self.sim = sim
        m, d = sim.model, sim.data
        self.box = d.body("bin_container")
        self.table = d.geom("table_plane").xpos[2] + m.geom("table_plane").size[2]
        self.bottles = [d.body(f"bottle_{i}") for i in (1, 2)]
        self.arms = ("left", "right")
        self.tips = [{m.body(f"{arm}_tip_{side}").id for side in self.arms} for arm in self.arms]
        self.robot = {i for i in range(m.nbody) if m.body(i).name.startswith(("left_", "right_"))}
        self.grips = np.zeros((2, 2), dtype=int)
        self.best = np.zeros(2)
        self.dwell = np.zeros(2, dtype=int)

    def step(self):
        m, d = self.sim.model, self.sim.data
        contacts = {b.id: set() for b in self.bottles}
        for a, b in m.geom_bodyid[d.contact.geom]:
            if a in contacts:
                contacts[a].add(b)
            if b in contacts:
                contacts[b].add(a)
        inside = self.sim.inside()
        closure = self.sim.observe()[[6, 13]]
        for i, bottle in enumerate(self.bottles):
            touching = contacts[bottle.id]
            axis = bottle.xmat.reshape(3, 3)[:, 2]
            upright = axis[2] > 0.95
            base = bottle.xpos
            height = base[2] - self.table
            local = (base - self.box.xpos) @ self.box.xmat.reshape(3, 3)
            over = abs(local[0]) + self.sim.radii[i] < 0.123 and abs(local[1]) + self.sim.radii[i] < 0.0865
            for j, tips in enumerate(self.tips):
                holding = tips <= touching and closure[j] >= self.min_closure
                self.grips[i, j] = self.grips[i, j] + 1 if holding else 0
                delta = d.site("tcp_" + self.arms[j]).xpos - base
                relative = delta - axis * np.clip(delta @ axis, 0.06, 0.16 if self.sim.tropicana else 0.23)
                if upright and np.linalg.norm(relative) < 0.06:
                    self.best[i] = max(self.best[i], 0.02)
            if self.grips[i].max() >= 6:
                stage = 0.05
                if upright and height >= 0.05:
                    stage = 0.12 if over and local[2] > 0.13 else 0.08
                self.best[i] = max(self.best[i], stage)
            placed = inside[i] and upright and not (touching & self.robot) and self.box.id in touching
            self.dwell[i] = self.dwell[i] + 1 if placed else 0
        settled = self.dwell >= 30
        # A placement must persist. Only approach, grip, lift and transport keep peak credit.
        credit = np.where(settled, 0.40, np.where(self.dwell > 0, 0.30, self.best))
        count = int(settled.sum())
        reward = credit.sum() + 0.20 * (count == 2)
        return dict(
            reward=round(float(reward), 4),
            settled_bottles=count,
            success=count == 2,
            credit=credit.tolist(),
            best=self.best.tolist(),
        )
