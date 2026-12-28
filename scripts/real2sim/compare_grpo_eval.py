"""Build a local comparison of held-out YAM evaluations from saved trajectories."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def longest_repeat(actions):
    runs = itertools.groupby(a.tobytes() for a in actions)
    offset = best = start = 0
    for _, group in runs:
        size = sum(1 for _ in group)
        if size > best:
            best, start = size, offset
        offset += size
    return start, best


def build(root):
    rows = []
    training = []
    for summary in sorted(root.glob("iter-*/*_summary.json")):
        folder = summary.parent
        evaluation = summary.name == "eval_summary.json"
        for episode in json.loads(summary.read_text())["episodes"]:
            path = folder / "traces" / Path(episode["metrics"]["trace"]).name
            with np.load(path) as data:
                actions = data["actions"]
                start, length = longest_repeat(actions)
                seconds = len(data["commands"]) / 30
            if not evaluation:
                training.append(length)
                continue
            movie = folder / f"eval-{episode['ep_idx'] + 1:02d}" / "ora.mp4"
            assert movie.is_file()
            row = dict(
                batch=int(folder.name[-4:]) + 1,
                seed=episode["seed"],
                video=str(movie.relative_to(root)),
                reward=episode["reward"],
                settled=episode["metrics"]["settled_bottles"],
                start=start / 6,
                duration=length / 6,
                seconds=seconds,
            )
            print(row)
            rows.append(row)
    if not rows:
        raise ValueError("Expected at least one evaluation")
    template = Path(__file__).with_suffix(".html").read_text()
    stats = dict(rows=rows, total=len(training), long=sum(x >= 30 for x in training))
    (root / "compare.html").write_text(template.replace("/*STATS*/", json.dumps(stats)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root)
