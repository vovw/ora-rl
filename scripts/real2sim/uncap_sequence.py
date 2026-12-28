"""Simulation-only sequencing of Ora's proposed joint targets."""

import numpy as np

from ora.playground.stations.yam_uncap_sort import UncapStation
from ora_sim.ora_uncap_scene.clearance import ArmClearance


class SequencedStation(UncapStation):
    prompt = (
        "Uncap all three markers one at a time. Grip the barrel with one hand and the cap with the other. "
        "Pull straight apart. Place the pen first while holding the cap still. "
        "Release the first piece in its box, lift that hand straight up and move it away before placing the second. "
        "All black caps go in the red box on the right. All pens go in the black box on the left. "
        "Keep the arms apart."
    )

    def randomize(self, d):
        super().randomize(d)
        self.first = None
        self.second = None
        self.pair = None
        self.handled = set()
        self.interventions = []
        self.mode = "both"
        self.conflicts = 0
        self.recoveries = 0

    def tcp(self, arm):
        return self.sim.data.site(("tcp_left", "tcp_right")[arm]).xpos

    def phase(self):
        # Latch an order only after the two pieces separate. Both hands can
        # cooperate freely on the grasp and the pull.
        for pair in self.reward.pairs:
            if pair.uncapped and pair.prefix not in self.handled and self.first is None:
                self.handled.add(pair.prefix)
                a, b = pair.grip
                if not (a > 0).any() or not (b > 0).any() or a.argmax() == b.argmax():
                    continue
                cap, pen = int(a.argmax()), int(b.argmax())
                self.first, self.second = pen, cap
                self.pair = pair
        if self.first is None:
            return None
        grip = self.pair.grip
        if grip[:, self.first].any():
            return "place"
        if self.tcp(self.first)[2] < 0.888:
            return "lift"
        if grip[:, self.second].any():
            return "second"
        self.first = self.second = self.pair = None
        return None

    def single(self, knots, arm):
        result = np.tile(self.tail, (len(knots), 1))
        sl = slice(7 * arm, 7 * arm + 7)
        result[:, sl] = np.asarray(knots)[:, sl]
        return result

    def lift(self, n, arm):
        # Small upward world-frame displacement, preserving current wrist
        # attitude. Use the same IK as the policy and keep both finger targets.
        q = self.joints()
        anchor = np.asarray(self.kin.encode(q), float)
        actions = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], (n, 2))
        actions[:, [9, 19]] = self.tail[[6, 13]]
        actions[:, 10 * arm + 2] = np.linspace(0, min(0.032, 0.945 - self.tcp(arm)[2]), n + 1)[1:]
        raised, _ = self.kin.plan(actions, anchor, self.tail, self.previous)
        result = self.single(raised, arm)
        result[:, [6, 13]] = self.tail[[6, 13]]
        return result

    def preflight(self, proposal):
        # Include braking time. A stationary command can still coast into the other arm.
        super().check_plan([*proposal, *([proposal[-1]] * 6)])

    def check_plan(self, knots):
        phase = self.phase()
        active = self.second if phase == "second" else self.first
        if phase == "lift":
            proposal = self.lift(len(knots), self.first)
        elif phase:
            proposal = self.single(knots, active)
        else:
            proposal = np.asarray(knots)
        self.mode = phase or "both"
        try:
            self.preflight(proposal)
            self.conflicts = 0
        except ArmClearance as exc:
            # Never send an untested fallback. Holding alone need not be safe
            # when there is momentum from the preceding chunk.
            self.conflicts += 1
            if self.conflicts > 8:
                raise
            moving = np.linalg.norm((proposal[-1] - self.tail).reshape(2, 7)[:, :6], axis=1)
            choices = []
            if phase is None:
                for arm in np.argsort(-moving):
                    if moving[arm] > 0.001:
                        choices.append(("left_only" if arm == 0 else "right_only", self.single(proposal, arm)))
            for fraction in (0.5, 0.25):
                choices.append((f"slow_{fraction}", self.tail + fraction * (proposal - self.tail)))
            choices.append(("wait", np.tile(self.tail, (len(knots), 1))))
            for mode, candidate in choices:
                try:
                    self.preflight(candidate)
                except ArmClearance:
                    continue
                proposal = candidate
                self.mode = mode
                self.recoveries += 1
                break
            else:
                raise exc
        for row, new in zip(knots, proposal, strict=True):
            row[:] = new
        self.interventions.append(self.mode)

    def execute(self, *args, **kwargs):
        result = super().execute(*args, **kwargs)
        result.update(
            motion=self.mode,
            clearance_recoveries=self.recoveries,
            assisted_chunks=sum(m != "both" for m in self.interventions),
        )
        return result
