"""Compare recorded Karma commands with passive MuJoCo replays, never drive a robot."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco as mj
import numpy as np

from ora.playground.stations.yam_sponge import TASK, make
from ora.robot.protocol import encode_jpeg_rgb
from scripts.real2sim.sponge_reward import SCORES


def rgb_file(path, im):
    path.write_bytes(encode_jpeg_rgb(np.ascontiguousarray(im), quality=85))


def replay(st, actions):
    # Evaluate actual recorded position commands, at the recorder's original 30 Hz.
    # This deliberately isolates physics from the live policy's kinematics and guard.
    s = st.sim
    poses = [s.data.qpos.copy()]
    inside = []
    joints = []
    for i, cmd in enumerate(actions):
        s.command(cmd)
        mj.mj_step(s.model, s.data, nstep=(33, 34, 33)[i % 3])
        mj.mj_forward(s.model, s.data)
        if s.data.warning.number.any():
            raise RuntimeError("MuJoCo warning")
        inside.append(s.inside())
        poses.append(s.data.qpos.copy())
        joints.append(s.observe())
    return np.array(poses), np.array(inside), np.array(joints)


def video(st, source, file, start, poses, counts):
    read = [
        "ffmpeg",
        "-v",
        "error",
        "-threads",
        "4",
        "-ss",
        str(start / 30),
        "-i",
        str(source),
        "-vf",
        r"select=not(mod(n\,3)),scale=640:360",
        "-vsync",
        "0",
        "-frames:v",
        str((len(counts) + 2) // 3),
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    write = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-s",
        "1280x408",
        "-r",
        "10",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(file),
    ]
    s = st.sim
    with subprocess.Popen(read, stdout=subprocess.PIPE) as src, subprocess.Popen(write, stdin=subprocess.PIPE) as dst:
        for i in range(0, len(counts), 3):
            frame = np.empty((408, 1280, 3), np.uint8)
            frame[:48] = [17, 28, 36]
            frame[48:, :640] = np.frombuffer(src.stdout.read(640 * 360 * 3), np.uint8).reshape(360, 640, 3)
            s.data.qpos[:] = poses[i]
            mj.mj_forward(s.model, s.data)
            st.top.update_scene(s.data, camera="top")
            frame[48:, 640:] = cv2.resize(st.top.render(), (640, 360), interpolation=cv2.INTER_AREA)
            n = int(counts[i - 1]) if i else 0
            for x, msg in [
                (16, f"RECORDED   /   {i / 30:04.1f} s"),
                (656, "MUJOCO   /   COMMAND REPLAY"),
                (1020, f"{n}/4     Reward {SCORES[n]:.1f}"),
            ]:
                cv2.putText(frame, msg, (x, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (222, 238, 242), 1, cv2.LINE_AA)
            dst.stdin.write(frame.tobytes())
    if src.returncode or dst.returncode:
        raise RuntimeError("video failed")


def run(args):
    folder = args.out
    folder.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(Path(__file__).with_name("sponge.html"), folder / "index.html")
    source = next(args.data.glob("videos/*.top/*/*.mp4"))
    a = np.load(args.arrays)
    st = make(SimpleNamespace(seed=0, task=TASK))
    rows = []
    try:
        for i in range(5):
            st.reset(i, TASK)
            idx = np.flatnonzero(a["idx"] == i)
            np.testing.assert_allclose(st.joints(), a["q"][idx[0]], atol=1e-6)
            out = folder / f"ep-{i + 1}"
            out.mkdir(exist_ok=True)
            obs = st.karma_observation()
            for n in ("top", "left_wrist", "right_wrist"):
                raw = cv2.imread(str(args.arrays.parent / f"{n}{i}.png"))[:, :, ::-1]
                real = (
                    raw[180:, 160:1120] if n == "top" else cv2.resize(raw, (640, 360), interpolation=cv2.INTER_LINEAR)
                )
                rgb_file(out / f"{n}-real.jpg", real)
                rgb_file(out / f"{n}-sim.jpg", obs[n.split("_")[0] + "_cam"])
            rgb_file(out / "full-real.jpg", cv2.imread(str(args.arrays.parent / f"top{i}.png"))[:, :, ::-1])
            for cam in ("top", "review"):
                st.top.update_scene(st.sim.data, camera=cam)
                rgb_file(out / ("full-sim.jpg" if cam == "top" else "review.jpg"), st.top.render())
            poses, inside, joints = replay(st, a["act"][idx])
            counts = inside.sum(axis=1)
            rewards = np.array(SCORES)[counts]
            np.savez_compressed(
                out / "trace.npz",
                qpos=poses,
                commands=a["act"][idx],
                recorded_state=a["q"][idx],
                simulated_state=joints,
                inside=inside,
                reward=rewards,
            )
            row = dict(
                episode=i + 1,
                seed=i,
                frames=len(idx),
                peak=int(counts.max()),
                final=int(counts[-1]),
                reward=float(rewards[-1]),
                joint_mae=np.abs(joints - a["q"][idx]).mean(0).tolist(),
            )
            print(row, flush=True)
            if (out / "original.mp4").exists():
                row["previous_video"] = True
            if (folder / "ep-4/contact.jpg").exists():
                row["contact_diagram"] = True
            rows.append(row)
            (folder / "results.json").write_text(json.dumps(rows, indent=2))
            if not args.stills:
                video(st, source, out / "compare.mp4", idx[0], poses, counts)
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-y",
                        "-i",
                        str(out / "compare.mp4"),
                        "-frames:v",
                        "1",
                        str(out / "poster.jpg"),
                    ],
                    check=True,
                )
    finally:
        st.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("arrays", type=Path)
    p.add_argument("--out", type=Path, default=Path("outputs/sponge"))
    p.add_argument("--stills", action="store_true")
    run(p.parse_args())
