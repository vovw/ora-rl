"""Occupancy reward with optional placement deadlines in simulation seconds."""

import os

DEADLINES = (15, 30, 45, 60)

TASK = "yam_sponge"
PROMPT = (
    "pick up the sponge ball lift it up nicely then drop it in the box and make sure you use "
    "only 1 hand at a time and do not touch the box"
)
SCORES = (0.0, 0.2, 0.4, 0.6, 1.0)


class SpongeReward:
    min_closure = 0.0

    def __init__(self, sim, *, timed=None):
        self.sim = sim
        self.timed = os.getenv("ORA_SPONGE_TIMED") == "1" if timed is None else timed
        self.placed_at = [None] * 4

    def step(self):
        return self.score(self.sim.inside(), self.sim.data.time)

    def score(self, inside, seconds):
        """Score balls still contained, ordered by their most recent entry."""
        for i, present in enumerate(inside):
            if not present:
                self.placed_at[i] = None
            elif self.placed_at[i] is None:
                self.placed_at[i] = float(seconds)
        placements = sorted((t, i) for i, t in enumerate(self.placed_at) if t is not None)
        count = len(placements)
        credit = [0.0] * 4
        bonus = 0.0
        for rank, (t, i) in enumerate(placements):
            # Allow only floating point drift from MuJoCo's 1 ms steps.
            on_time = not self.timed or t <= DEADLINES[rank] + 1e-8
            credit[i] = 0.20 if on_time else 0.15
            if rank == 3 and on_time:
                bonus = 0.20
        return dict(
            reward=round(sum(credit) + bonus, 2),
            success=count == 4,
            balls_inside=count,
            credit=credit,
            completion_bonus=bonus,
            occupancy_reward=SCORES[count],
            placement_seconds=list(self.placed_at),
        )
