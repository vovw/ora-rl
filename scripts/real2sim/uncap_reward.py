"""Milestones sampled at 30 Hz by the offline YAM station."""

import numpy as np

TASK = "yam_uncap_sort"


class PairReward:
    min_closure = 0.05

    def __init__(self, sim, prefix):
        self.prefix = prefix
        self.sim = sim
        self.tips = [
            {sim.model.body(f"{arm}_tip_{side}").id for side in ("left", "right")} for arm in ("left", "right")
        ]
        self.grip = np.zeros((2, 2), int)
        self.placed = np.zeros(2, int)
        self.best = 0.0
        self.pull_window = 0
        self.clear_ticks = 0
        self.uncapped = False
        self.stable_ticks = 0

    def step(self, inside):
        m, d = self.sim.model, self.sim.data
        contacts = m.geom_bodyid[d.contact.geom]
        closure = self.sim.observe()[[6, 13]]
        for i, name in enumerate(("cap", "marker")):
            obj = m.body(self.prefix + name).id
            touching = set(contacts[np.any(contacts == obj, axis=1)].flat)
            for j, tips in enumerate(self.tips):
                held = tips <= touching and closure[j] > self.min_closure
                self.grip[i, j] = self.grip[i, j] + 1 if held else 0
        held = self.grip >= 3
        dual = bool(np.any(held[0] & held[1, ::-1]))
        gap, out = self.sim.removal(self.prefix)
        if held[1].any():
            self.best = max(0.05, self.best)
        if dual and not out:
            self.pull_window = 12
            self.best = max(0.15, self.best)
        self.clear_ticks = self.clear_ticks + 1 if out and self.pull_window else 0
        self.pull_window = max(0, self.pull_window - 1)
        if self.clear_ticks >= 3:
            self.uncapped = True
            self.best = max(0.4, self.best)
        self.placed = np.where(np.array(inside) & self.uncapped & out, self.placed + 1, 0)
        count = int(np.sum(self.placed >= 3))
        if count:
            self.best = max(self.best, 0.85 if count == 2 else 0.6)
        stable = all(
            np.linalg.norm(d.joint(self.prefix + n + "_joint").qvel[:3]) < 0.02
            and np.linalg.norm(d.joint(self.prefix + n + "_joint").qvel[3:]) < 1
            for n in ("marker", "cap")
        )
        self.stable_ticks = self.stable_ticks + 1 if self.placed.min() > 0 and stable else 0
        success = self.stable_ticks >= 30
        return dict(
            reward=1.0 if success else self.best,
            success=success,
            credit=(self.placed >= 3).astype(float).tolist(),
            cap_in_red=inside[0],
            marker_in_black=inside[1],
            dual_grip=dual,
            uncapped=self.uncapped,
            separated=out,
            gap_mm=round(gap * 1000, 2),
            stable_ticks=self.stable_ticks,
        )


class UncapReward:
    min_closure = PairReward.min_closure

    def __init__(self, sim):
        from scripts.real2sim.uncap_sort import PREFIXES

        self.sim = sim
        self.pairs = [PairReward(sim, prefix) for prefix in PREFIXES]

    def step(self):
        inside = self.sim.inside()
        stages = [pair.step(inside[i * 2 : i * 2 + 2]) for i, pair in enumerate(self.pairs)]
        completed = sum(stage["success"] for stage in stages)
        return dict(
            success=completed == 3,
            reward=round(sum(stage["reward"] for stage in stages) / 3, 6),
            credit=[sum(stage["credit"][j] for stage in stages) / 3 for j in range(2)],
            sorted_markers=completed,
            caps_in_red=sum(inside[::2]),
            pens_in_black=sum(inside[1::2]),
            uncapped_count=sum(stage["uncapped"] for stage in stages),
            stable_ticks=min(stage["stable_ticks"] for stage in stages),
            pairs=dict(zip(("middle", "near", "far"), stages, strict=True)),
        )
