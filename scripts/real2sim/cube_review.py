"""Re-render saved MuJoCo states locally, including the review camera."""

import argparse
import html
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco as mj
import numpy as np

from ora.playground.stations.yam_cube_stack import TASK, make


def render(out):
    info = json.loads((out / "result.json").read_text())
    trace = np.load(out / "trace.npz")
    st = make(SimpleNamespace(seed=info["seed"], task=TASK))
    m, d = st.sim.model, st.sim.data
    poses = trace["qpos"]
    assert len(poses) == len(trace["rewards"]) + 1 == len(trace["commands"]) + 1
    assert np.array_equal(poses[0], d.qpos)
    peaks = np.zeros(3)
    try:
        with subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-s",
                "1280x720",
                "-pix_fmt",
                "rgb24",
                "-r",
                "15",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out / "ora.mp4"),
            ],
            stdin=subprocess.PIPE,
        ) as video:
            for i, q in enumerate(poses):
                d.qpos[:] = q
                mj.mj_forward(m, d)
                peaks = np.maximum(peaks, [d.body(n).xpos[2] - 0.75 - st.sim.edge / 2 for n in st.sim.names])
                if i % 2 and i != len(poses) - 1:
                    continue
                top, left, right = st.views()
                st.wrist.update_scene(d, camera="tower")
                frame = np.vstack(
                    [np.hstack([cv2.resize(top, (640, 360)), st.wrist.render()]), np.hstack([left, right])]
                )
                frame[:40] = [17, 23, 25]
                reward = trace["rewards"][i - 1] if i else 0.0
                cv2.putText(
                    frame,
                    f"Ora base   /   24 GB      {i / 30:.1f} s      Reward {reward:.3f}",
                    (16, 29),
                    0,
                    0.76,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                for x, y, label in [
                    (14, 346, "TOP"),
                    (654, 346, "SIDE / REVIEW"),
                    (14, 706, "LEFT WRIST"),
                    (654, 706, "RIGHT WRIST"),
                ]:
                    cv2.putText(frame, label, (x, y), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                video.stdin.write(frame.tobytes())
            cv2.imwrite(str(out / "end.jpg"), frame[:, :, ::-1])
        if video.returncode:
            raise RuntimeError("ffmpeg failed")
        print("Peak center lift (mm)", dict(zip(st.sim.letters, np.round(peaks * 1000, 1))))
        print("Final centers", [(letter, d.body(n).xpos.round(4)) for letter, n in zip(st.sim.letters, st.sim.names)])
        print("Gripper closure", 1 - poses[:, [6, 14]].min(0) / 0.04695)
        print("Any pair/tower", trace["inside"].any(axis=0))
    finally:
        st.close()
    parent_label = "All prompts" if out.name.startswith("ep-") else "Scripted comparison"
    goal = "middle, left, right" if info.get("goal") == "position" else "red A, green F, blue T"
    page = f"""<!doctype html><html lang="en">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta charset="utf-8"><title>Base Ora · Cube stack</title>
<style>body{{background:#111719;color:#ecf4f3;font:17px/1.55 system-ui;
max-width:1100px;margin:4% auto;padding:0 3%}}
video{{width:100%;border-radius:14px}}a,small{{color:#98e0bd}}p{{color:#ccdad8}}</style>
<small>MODAL &nbsp; / &nbsp; {html.escape(info["gpu"].split(",")[0])} &nbsp; / &nbsp; ORA BASE FP8</small>
<h1>Cube stack · Seed 0</h1>
<p>{html.escape(info["prompt"])}</p>
<video controls muted playsinline preload="metadata" src="ora.mp4"></video>
<h2>{"Success" if info["success"] else "Incomplete"} · Reward {info["reward"]:.3f}</h2>
<p>{info["sim_seconds"]:.2f} simulated seconds · {html.escape(info["stop"])}
{html.escape(info.get("blocked_pair", ""))}</p>
<p>Goal from bottom to top — {goal}. The side camera is only for review.
Replay rendered locally from saved simulation states.</p>
<a href="trace.npz">Actions and joint traces</a> · <a href="result.json">Metrics</a>
 · <a href="../">{parent_label}</a></html>"""
    (out / "index.html").write_text(page)
    p = out.parent / "index.html"
    if p.exists():
        s = p.read_text()
        tag = "<h1>Alphabet stack</h1>"
        if out.name not in s:
            p.write_text(s.replace(tag, tag + f'<p><a href="{out.name}/">Watch the base Ora trial on Modal →</a></p>'))


def review(root):
    episodes = sorted(root.glob("ep-*/result.json"))
    if not episodes:
        return render(root)
    results = []
    links = []
    for path in episodes:
        ep = path.parent
        if not (ep / "index.html").exists() or not (ep / "ora.mp4").exists():
            render(ep)
        r = json.loads(path.read_text())
        with np.load(ep / "trace.npz") as trace:
            pair, tower = trace["inside"].reshape(-1, 2).any(axis=0)
        r.update(any_pair=bool(pair), any_tower=bool(tower))
        results.append(r)
        links.append(
            f'<article><h2><a href="{ep.name}/">Watch episode {r["episode"]}</a> · '
            f'Reward {r["reward"]:.3f}</h2><p>{html.escape(r["prompt"])}</p>'
            f'{r["sim_seconds"]:.1f} s · {html.escape(r["stop"])} · '
            f'Pair reached {bool(pair)} · Tower reached {bool(tower)}</article>'
        )
    successes = sum(r["success"] for r in results)
    mean = np.mean([r["reward"] for r in results])
    (root / "summary.json").write_text(json.dumps(results, indent=2))
    (root / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Ora base · Prompt comparison</title><style>body{background:#111719;color:#ecf4f3;'
        'font:17px/1.5 system-ui;max-width:850px;margin:4% auto;padding:0 3%}a{color:#98e0bd}'
        'article{border-top:1px solid #456;padding:12px 0}</style>'
        '<h1>Cube stack · Ora base</h1>'
        f'<p>{successes}/{len(results)} successful · Mean reward {mean:.3f} · '
        '<a href="summary.json">Metrics</a></p>'
        '<p>One attempt per prompt. Fixed scene and policy seed, fresh context each time.</p>'
        + "".join(links)
    )
    print(root, successes, "successes, mean reward", mean)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    review(parser.parse_args().out)
