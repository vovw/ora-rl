from scripts.real2sim.sponge_reward import SpongeReward


def placements(times, timed=True):
    scorer = SpongeReward(None, timed=timed)
    return [scorer.score([i < n for i in range(4)], t) for n, t in enumerate(times, 1)]


def test_deadlines_inclusive_and_earlier_misses_preserved():
    assert [r["reward"] for r in placements([15, 30, 45, 60])] == [.20, .40, .60, 1.]
    rows = placements([18, 28, 42, 57])
    assert [r["reward"] for r in rows] == [.15, .35, .55, .95]
    assert rows[-1]["success"] and rows[-1]["occupancy_reward"] == 1.
    assert placements([15.001, 31, 46, 60])[-1]["reward"] == .85
    assert placements([19, 31, 46, 60], timed=False)[-1]["reward"] == 1.


def test_placement_order_and_removal():
    scorer = SpongeReward(None, timed=True)
    assert scorer.score([0, 0, 1, 0], 16)["reward"] == .15
    assert scorer.score([1, 0, 1, 0], 25)["credit"] == [.20, 0., .15, 0.]
    assert scorer.score([1, 0, 1, 0], 41)["reward"] == .35
    assert scorer.score([1, 0, 0, 0], 42)["reward"] == .15
    assert scorer.score([1, 0, 1, 0], 43)["reward"] == .30
