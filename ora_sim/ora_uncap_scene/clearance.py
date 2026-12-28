"""Check left versus right collision surfaces in MuJoCo, including wrist cameras."""

import mujoco as mj
import numpy as np


class ArmClearance(RuntimeError):
    pass


class ArmGuard:
    def __init__(self, model, margin=0.03):
        self.model = model
        self.margin = margin
        self.minimum = float("inf")

        def geoms(side):
            ids = [
                i
                for i, b in enumerate(model.geom_bodyid)
                if model.body(b).name.startswith(side + "_") and (model.geom_contype[i] or model.geom_conaffinity[i])
            ]
            if not ids:
                raise ValueError(f"No collision geometry for {side} arm")
            return np.array(ids)

        self.left, self.right = geoms("left"), geoms("right")
        self.range = max(0.06, margin + 0.001)
        self.bound2 = (model.geom_rbound[self.left, None] + model.geom_rbound[self.right] + self.range) ** 2

    def check(self, d):
        m = self.model
        delta = d.geom_xpos[self.left, None] - d.geom_xpos[self.right]
        if not np.isfinite(delta).all():
            raise ArmClearance("Invalid arm geometry")
        for i, j in zip(*np.nonzero(np.einsum("ijk,ijk->ij", delta, delta) <= self.bound2)):
            a, b = self.left[i], self.right[j]
            gap = mj.mj_geomDistance(m, d, a, b, self.range, None)
            self.minimum = min(self.minimum, gap)
            if not np.isfinite(gap) or gap < self.margin:
                names = [m.body(m.geom_bodyid[g]).name for g in (a, b)]
                raise ArmClearance(f"{names[0]} / {names[1]} at {gap * 1000:.1f} mm")
