"""Compare simulated object motion against frame-aligned Episode 2 measurements."""

import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
import subprocess
import cv2
import numpy as np
import mujoco as mj
from scripts.real2sim.roll_marker import RollMarkerSim, EP, DEFAULT, SCENE, TABLE

RECORDS = DEFAULT.parent / "roll-marker"
OUT = RECORDS.parents[1] / "marker/roll-marker"


def replay():
    sim = RollMarkerSim(SCENE)
    m, d = sim.model, sim.data
    q = np.load(RECORDS / "recorded.npz")["q"]
    q[:, [6, 13]] = 0.04695 * (1 - q[:, [6, 13]])
    q = np.insert(q, [7, 14], q[:, [6, 13]], axis=1)
    # Follow measured arm motion, leaving both pairs of finger sliders dynamic.
    # Forcing a measured aperture through the rigid barrel creates impossible
    # overlap and spurious impulses. No object pose is set after reset.
    poses = []
    dt = m.opt.timestep
    arm = np.r_[0:6, 8:14]
    velocities = np.diff(q, axis=0) * 30
    tick = 0
    for i, row in enumerate(q):
        d.qpos[arm] = row[arm]
        mj.mj_forward(m, d)
        poses.append(d.qpos.copy())
        if i % 90 == 0:
            print(i, np.round(d.qpos[-14:-11], 3), round(d.body("roll").xmat[-1], 2), np.round(d.qpos[-7:-4], 3))
        if i + 1 == len(q):
            break
        vel = velocities[i]
        while (tick + 0.5) * dt < (i + 1) / 30:
            target = row + vel * (tick * dt - i / 30)
            d.qpos[arm] = target[arm]
            d.qvel[arm] = vel[arm]
            d.ctrl[:] = target[sim.addr]
            mj.mj_step(m, d)
            if d.warning.number.any():
                raise RuntimeError(d.time)
            tick += 1
    poses = np.asarray(poses)
    stats = diagnostics(sim, poses, q)
    print(stats)
    np.save(RECORDS / "replay.npy", poses)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diagnostics.json").write_text(json.dumps(stats, indent=2))


def diagnostics(sim, poses, reference):
    """Report measured-arm replay errors separately from physical task success."""
    m, d = sim.model, sim.data
    marker, roll = m.body("marker").id, m.body("roll").id
    left, right = [{m.body(f"{arm}_tip_{side}").id for side in ("left", "right")} for arm in ("left", "right")]
    best = streak = 0
    penetration = 0.0
    stood = False
    for i, pose in enumerate(poses):
        d.qpos[:] = pose
        mj.mj_forward(m, d)
        touch = set()
        for c in d.contact:
            pair = set(m.geom_bodyid[c.geom])
            if marker in pair:
                touch.update(pair)
            if roll in pair and pair.intersection(right):
                penetration = max(penetration, -float(c.dist))
        if left <= touch and pose[-5] > TABLE + 0.06:
            streak += 1
            best = max(streak, best)
        else:
            streak = 0
        if i == 450:
            stood = sim.inside()[0]
    gap = slice(100, 250)
    return dict(
        frames=len(poses),
        roll_standing_at_15s=stood,
        marker_peak_center_above_table_mm=round(float(poses[:, -5].max() - TABLE) * 1000, 1),
        marker_held_above_60mm_seconds=round(best / 30, 2),
        right_measured_gap_mm=round(float(reference[gap, 14:16].sum(axis=1).mean()) * 1000, 1),
        right_sim_gap_mm=round(float(poses[gap, 14:16].sum(axis=1).mean()) * 1000, 1),
        max_right_finger_paper_overlap_mm=round(penetration * 1000, 1),
        final_inserted=sim.inside()[1],
    )


def render():
    from scripts.real2sim.ora_eval import optics

    OUT.mkdir(parents=True, exist_ok=True)
    sim = RollMarkerSim(SCENE)
    m, d = sim.model, sim.data
    poses = np.load(RECORDS / "replay.npy")
    maps = optics(SCENE / "lenses.json")
    cap = cv2.VideoCapture(str(EP / "episode-02-multiview.mp4"))
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1696x720",
        "-r",
        "10",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(OUT / "match.mp4"),
    ]
    with mj.Renderer(m, 480, 848) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:

        def view(c):
            renderer.update_scene(d, camera=c)
            return renderer.render()[:, :, ::-1]

        for i, pose in enumerate(poses):
            ok, real = cap.read()
            if not ok:
                raise RuntimeError(i)
            if i % 3:
                continue
            d.qpos[:] = pose
            mj.mj_forward(m, d)
            top = view("top")
            wrists = [
                cv2.resize(
                    cv2.remap(
                        cv2.resize(view(c), (640, 360)), uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                    ),
                    (424, 240),
                )
                for c, uv in zip(("left", "right"), maps)
            ]
            frame = np.hstack([real, np.vstack([top, np.hstack(wrists)])])
            if i == 0:
                cv2.imwrite(str(OUT / "start.jpg"), frame)
            proc.stdin.write(frame.tobytes())
    cap.release()
    if proc.returncode:
        raise RuntimeError(proc.returncode)


if __name__ == "__main__":
    replay()
    render()
