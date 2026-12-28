"""Final GRPO score sampled at 30 Hz. No time or action penalties."""

import numpy as np

TASK = "yam_roll_marker"


class RollReward:
    min_closure = 0.05

    def __init__(self, sim):
        self.sim = sim
        self.tips = [
            {sim.model.body(f"{arm}_tip_{side}").id for side in ("left", "right")} for arm in ("left", "right")
        ]
        self.best = np.zeros(2)
        self.grip = np.zeros((2, 2), int)
        self.upright_ticks = self.insert_ticks = 0
        self.stood = False

    def step(self):
        from scripts.real2sim.roll_marker import TABLE, H, L, BORE

        m, d = self.sim.model, self.sim.data
        roll, pen = d.body("roll"), d.body("marker")
        up, inside = self.sim.inside()
        self.upright_ticks = self.upright_ticks + 1 if up else 0
        self.stood |= self.upright_ticks >= 15
        self.insert_ticks = self.insert_ticks + 1 if inside and self.stood else 0
        success = self.insert_ticks >= 30
        contacts = m.geom_bodyid[d.contact.geom]
        closure = self.sim.observe()[[6, 13]]
        for i, obj in enumerate((roll, pen)):
            if i and not (self.stood and up):
                self.grip[i] = 0
                continue
            touching = set(contacts[contacts[:, 0] == obj.id, 1]) | set(contacts[contacts[:, 1] == obj.id, 0])
            axis = obj.xmat.reshape(3, 3)[:, 2]
            reach = np.inf
            for j, arm in enumerate(("left", "right")):
                held = self.tips[j] <= touching and closure[j] > self.min_closure
                self.grip[i, j] = self.grip[i, j] + 1 if held else 0
                delta = d.site("tcp_" + arm).xpos - obj.xpos
                reach = min(reach, np.linalg.norm(delta - axis * np.clip(delta @ axis, -0.04, 0.04)))
            stage = (0.05 if i == 0 else 0.06) * np.clip(1 - reach / 0.16, 0, 1)
            if self.grip[i].max() >= 4:
                if not i:
                    stage = 0.12 + 0.16 * abs(axis[2])
                else:
                    low = obj.xpos - np.copysign(L / 2, axis[2]) * axis
                    stage = 0.13
                    if obj.xpos[2] > TABLE + 0.045:
                        stage = 0.20
                        dist = np.linalg.norm(low[:2] - roll.xpos[:2])
                        if abs(axis[2]) > 0.80 and low[2] > TABLE + H - 0.005:
                            stage += 0.16 * np.clip(1 - dist / 0.12, 0, 1)
                        if abs(axis[2]) > 0.90 and dist < BORE - 0.006 and TABLE < low[2] < TABLE + H - 0.01:
                            stage = 0.44
            self.best[i] = max(self.best[i], stage)
        a = 0.40 if up and self.stood else (0.32 if up else self.best[0])
        b = (0.60 if success else 0.50 if inside else self.best[1]) if up and self.stood else 0.0
        return dict(
            reward=round(float(a + b), 5),
            success=bool(success),
            credit=[float(a), float(b)],
            upright=up,
            inserted=inside,
            upright_ticks=self.upright_ticks,
            insert_ticks=self.insert_ticks,
        )
