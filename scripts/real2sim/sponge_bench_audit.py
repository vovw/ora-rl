"""Audit saved evaluation outputs against poses, scoring rules and replay durations."""

import argparse
import json
import subprocess
from types import SimpleNamespace

import numpy as np

from scripts.real2sim.sponge_bench import MODELS, OUT, V2, FREE_BOX, PHYSICS, PROFILES, BenchReward, aggregate, manifest


def audit(model, *, partial=False):
    layouts, digest = manifest()
    root = OUT / model
    config = json.loads((root / "config.json").read_text())
    assert config["expected_weight_sha256"] == MODELS[model][1]
    assert config["manifest_sha256"] == digest
    results = json.loads((root / "results.json").read_text())
    if V2:
        assert config["physics"] == PHYSICS and config["hold_profiles"] == PROFILES
    if partial:
        assert 0 < len(results) <= 30
        layouts = layouts[: len(results)]
    assert len(results) == len(layouts)
    for r, layout in zip(results, layouts, strict=True):
        ep = root / f"ep-{layout['episode']}"
        assert json.loads((ep / "result.json").read_text()) == r
        assert r["layout"] == layout and r["seed"] == layout["seed"]
        assert r["fixed_box"] == (not FREE_BOX) and r["stabilized"] and not r["recoveries"] and not r["recover_idle"]
        assert r["time_limit_s"] == 60
        if config["health"].get("ora_text_trace") and "trace_file" in r:
            assert r["trace_file"] == layout["id"] + ".jsonl"
            events = [json.loads(line) for line in (root / r["trace_file"]).read_text().splitlines()]
            assert len(events) == r["physics_requests"]
            turns = [turn for event in events for turn in event["turns"]]
            assert [turn["seq"] for turn in turns] == list(range(len(turns)))
            assert sum(bool(turn["text"]) for turn in turns) == r["text_turns"]
            for j, event in enumerate(events):
                assert event["request"] == j and event["seed"] == layout["seed"]
                assert event["scene"] == layout["id"] and event["model"] == model
                assert event["sim_seconds"] == round(event["tick"] / 30, 3)
                assert event["tick"] <= r["frames"]
        n = layout["total"]
        reward = BenchReward(SimpleNamespace(ids=range(n)))
        frames = r["frames"]
        with np.load(ep / "trace.npz", allow_pickle=False) as trace:
            assert 0 <= frames <= 1800
            if V2:
                holds = trace["hold_ticks"]
                pattern = PROFILES[r["seed"] % len(PROFILES)]
                assert sum(holds) == r["hold_ticks"]
                start = 0
                for i, wait in enumerate(holds):
                    assert wait == min(pattern[i % len(pattern)], 1800 - start)
                    if wait:
                        assert start > 0
                        assert np.all(trace["commands"][start : start + wait] == trace["commands"][start - 1])
                    start = min(1800, start + wait + 5)
                assert start == frames
            else:
                assert frames % 5 == 0
            assert len(trace["commands"]) == len(trace["reward"]) == len(trace["inside"]) == frames
            assert trace["qpos"].shape == (frames + 1, 23 + 7 * n)
            np.testing.assert_allclose(trace["qpos"][0], layout["qpos"], rtol=0, atol=1e-9)
            if not FREE_BOX:
                assert np.all(trace["qpos"][:, :7] == trace["qpos"][0, :7])
            assert np.isfinite(trace["commands"]).all() and np.isfinite(trace["qpos"]).all()
            for j, flags in enumerate(trace["inside"], 1):
                score = reward.score(flags.tolist(), round(j / 30, 3))
                np.testing.assert_allclose(score["reward"], trace["reward"][j - 1], rtol=0, atol=1e-9)
            if frames:
                assert r["inside"] == trace["inside"][-1].tolist()
                assert r["reward"] == score["reward"]
        assert r["success"] == all(r["inside"])
        assert r["strict_success"] == (r["success"] and r["box_touch_ticks"] == r["both_hands_ticks"] == 0)
        info = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=width,height,nb_frames",
                    "-of",
                    "json",
                    str(root / (layout["id"] + ".mp4")),
                ]
            )
        )["streams"][0]
        assert (info["width"], info["height"]) == (1280, 900)
        # A rejected chunk or a policy completion may have a final unexecuted observation.
        if V2:
            assert int(info["nb_frames"]) == frames + 1
        else:
            assert 1 <= int(info["nb_frames"]) - frames // 5 <= 2
    summary = aggregate(results)
    assert summary == json.loads((OUT / "summary.json").read_text())[model]["all"]
    print(model, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=[*MODELS, "both"], nargs="?", default="both")
    name = parser.parse_args().model
    for key in MODELS if name == "both" else [name]:
        audit(key)
