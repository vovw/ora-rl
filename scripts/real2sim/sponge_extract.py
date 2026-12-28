"""Extract frame-aligned starts and position commands for the five SpongeRL episodes."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def extract(root, out):
    out.mkdir(exist_ok=True, parents=True)
    rows = pq.read_table(root / "data").sort_by("index")
    idx = rows["episode_index"].to_numpy()
    episodes, starts = np.unique(idx, return_index=True)
    np.testing.assert_array_equal(episodes, np.arange(5))
    np.testing.assert_array_equal(rows["frame_index"].to_numpy()[starts], 0)
    np.testing.assert_array_equal(rows["index"].to_numpy(), np.arange(len(idx)))
    q = np.array(rows["observation.state"].to_pylist(), float)
    act = np.array(rows["action"].to_pylist(), float)
    if not (q.shape == act.shape == (len(idx), 14) and np.isfinite(q).all() and np.isfinite(act).all()):
        raise ValueError("Expected one finite 14D state and action per frame")
    np.savez(out / "data.npz", q=q, idx=idx, act=act)
    for name in ("top", "left_wrist", "right_wrist"):
        (video,) = (root / "videos" / f"observation.images.{name}").glob("*/*.mp4")
        select = "+".join(f"eq(n\\,{i})" for i in starts)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-threads",
                "6",
                "-i",
                str(video),
                "-vf",
                "select=" + select,
                "-vsync",
                "0",
                "-frames:v",
                "5",
                "-start_number",
                "0",
                "-y",
                str(out / (name + "%d.png")),
            ],
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    extract(args.data, args.out)
