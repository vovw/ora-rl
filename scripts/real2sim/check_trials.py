"""Offline LeRobot integrity checks and sampled I2RT pose comparisons."""

import argparse
import os
from contextlib import ExitStack
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

from ora.robot.poses import BOTTLE_DEMO_Q, HOME_Q
from scripts.real2sim.collect import BASE, ROOT, VIEWS


def at_home(q, target=HOME_Q):
    err = np.abs(q - target).reshape(2, 7)
    return np.all(err[:, :6] <= np.deg2rad(5)) and np.all(err[:, 6] <= 0.05)


def check(root, expected, snapshots):
    target = BOTTLE_DEMO_Q if root.name.endswith("-demo") else HOME_Q
    rows = pq.read_table(root / "data").sort_by("index")
    episodes = pq.read_table(root / "meta/episodes").sort_by("episode_index").to_pylist()
    if not episodes:
        raise ValueError("No saved episodes")
    frames = {}
    samples = {}
    issues = []
    for ep in episodes:
        i = ep["episode_index"]
        data = rows.slice(ep["dataset_from_index"], ep["length"])
        n = len(data)
        if (
            n < 2
            or n != ep["length"]
            or set(data["episode_index"].to_pylist()) != {i}
            or data["frame_index"].to_pylist() != list(range(n))
        ):
            raise ValueError(f"Invalid frame indexes for episode {i}")
        q, a = [np.array(data[k].to_pylist()) for k in ("observation.state", "action")]
        t = data["loop_seconds"].to_numpy()
        if q.shape != (n, 14) or a.shape != q.shape or not all(np.isfinite(v).all() for v in (q, a, t)):
            raise ValueError(f"Invalid state/action/timing for episode {i}")
        dt = np.diff(t)
        fps = 1 / dt.mean()
        # Separate stationary encoder startup from motion.
        start = np.searchsorted(t, t[0] + 1.0)
        warmup = start if start < len(dt) and all(at_home(row, target) for row in q[: start + 1]) else 0
        active = dt[warmup:]
        if dt.min() <= 0 or active.max() > 0.1 or 1 / active.mean() < 27:
            issues.append(f"Trial {i + 1} timing")
        if not at_home(q[0], target) or not at_home(q[-1], target):
            issues.append(f"Trial {i + 1} Home")
        if np.min(np.ptp(q[:, [6, 13]], axis=0)) < 0.1:
            issues.append(f"Trial {i + 1} little movement in one or both grippers")
        print(f"Trial {i + 1:02}  {n} rows  {fps:.1f} Hz  longest gap {dt.max() * 1000:.0f} ms")
        if snapshots:
            for j in sorted({0, int(q[:, 6].argmax()), int(q[:, 13].argmax())}):
                samples[i, j] = (q[j], {})
        for role, name in VIEWS.items():
            key = f"videos/observation.images.{role}"
            path = root / key / f"chunk-{ep[key + '/chunk_index']:03}" / f"file-{ep[key + '/file_index']:03}.mp4"
            start = round(ep[key + "/from_timestamp"] * 30)
            end, picks = frames.setdefault(path, (0, {}))
            if start != end:
                raise ValueError(f"Noncontiguous video {path}")
            for trial, j in samples:
                if trial == i:
                    picks[start + j] = (trial, j, name)
            frames[path] = (start + n, picks)
    for path, (count, picks) in frames.items():
        with av.open(str(path)) as video:
            decoded = 0
            for j, frame in enumerate(video.decode(video=0)):
                if (frame.width, frame.height) != (1280, 720):
                    raise ValueError(f"Unexpected resolution in {path}")
                if j in picks:
                    trial, k, name = picks[j]
                    rgb = frame.to_ndarray(format="rgb24")
                    samples[trial, k][1][name] = (
                        rgb[180:720, 160:1120]
                        if name == "top"
                        else cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_AREA)
                    )
                decoded += 1
            if decoded != count:
                raise ValueError(f"{path} decoded {decoded}, expected {count}")
    print(f"Decoded all three views across {len(episodes)} episodes")
    if samples:
        render(samples, root.name)
    if len(episodes) != expected:
        issues.append(f"Expected {expected} trials")
    for issue in issues:
        print("Review:", issue)
    return int(bool(issues))


def render(samples, run):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("EGL_PLATFORM", "surfaceless")
    import mujoco as mj

    folder = ROOT / "outputs/home-fit"
    model = mj.MjModel.from_xml_path(str(folder / "scene.xml"))
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    out = folder / "trials" / run
    out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        cameras = {w: stack.enter_context(mj.Renderer(model, height=w * 9 // 16, width=w)) for w in (960, 640)}
        links = []
        for (i, j), (q, images) in samples.items():
            for side, arm in zip(("left", "right"), q.reshape(2, 7), strict=True):
                finger = 0.04695 * np.clip(1 - arm[6], 0, 1)
                for k, value in enumerate([*arm[:6], finger, finger], 1):
                    data.joint(f"{side}_joint{k}").qpos[0] = value
            mj.mj_forward(model, data)
            panels = []
            for name in VIEWS.values():
                real = images[name]
                r = cameras[real.shape[1]]
                r.update_scene(data, camera=name)
                panels.append(cv2.resize(np.hstack([real, r.render()]), (1280, 360), interpolation=cv2.INTER_AREA))
            file = f"trial-{i + 1:02}-{j}.jpg"
            if not cv2.imwrite(str(out / file), np.vstack(panels)[:, :, ::-1]):
                raise OSError(file)
            links.append(f'<h2>Trial {i + 1} · frame {j}</h2><img loading="lazy" width="100%" src="{file}">')
    (out / "index.html").write_text(
        '<meta charset="utf-8"><style>body{background:#18212b;color:white;font:16px system-ui;'
        "max-width:1280px;margin:auto}</style><h1>Real | I2RT measured pose</h1>"
        "<p>Top, left wrist, right wrist. Sim objects stay at their initial poses."
        " Samples show the start and peak gripper closures.</p>" + "".join(links)
    )
    print(f"http://localhost:8676/trials/{run}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--snapshots", action="store_true")
    args = parser.parse_args()
    root = args.root or max((BASE / "trials").glob("bottles-*"))
    raise SystemExit(check(root, args.episodes, args.snapshots))
