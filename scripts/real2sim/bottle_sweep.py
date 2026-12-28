"""Paired evaluation on new layouts. Only the simulator runs on Yambox."""

import argparse
import asyncio
import copy
import csv
import io
import json
import subprocess
import time
import xml.etree.ElementTree as ET
from contextlib import AsyncExitStack
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from ora.playground.presets import PRESETS
from ora.playground.stations.yam_bottles import BottleStation
from ora.robot.client import StreamingPolicyClient
from scripts.real2sim.bottle_sim import BottleSim
from scripts.real2sim.two_bottle_reward import TwoBottleReward

SEEDS = range(1000, 1100)
SCORES = ("shaped", "sparse", "penalized")


class Scores(TwoBottleReward):
    def __init__(self, sim):
        super().__init__(sim)
        self.origin = self.box.xpos[:2].copy()
        self.tilt_ticks = np.zeros(2, int)
        self.tipped = np.zeros(2, bool)
        self.fell = np.zeros(2, bool)
        self.moved = False
        self.history = []

    def step(self):
        row = super().step()
        for i, bottle in enumerate(self.bottles):
            self.tilt_ticks[i] = self.tilt_ticks[i] + 1 if bottle.xmat[8] < 0.5 else 0
            self.tipped[i] |= self.tilt_ticks[i] >= 9
            self.fell[i] |= bottle.xpos[2] < self.table - 0.05
        self.moved |= bool(np.linalg.norm(self.box.xpos[:2] - self.origin) > 0.05)
        tips, falls = int((self.tipped & ~self.fell).sum()), int(self.fell.sum())
        penalty = round(0.10 * tips + 0.20 * falls + 0.05 * self.moved, 4)
        row.update(
            shaped=row["reward"],
            sparse=(0.0, 0.4, 1.0)[row["settled_bottles"]],
            penalized=round(row["reward"] - penalty, 4),
            penalty=penalty,
            tips=tips,
            falls=falls,
            box_moved=self.moved,
        )
        self.history.append(row.copy())
        return row


class Sweep(BottleStation):
    scorer = Scores

    def randomize(self, d):
        rng = np.random.default_rng(self.seed)
        box = d.joint("bin_joint").qpos
        box[:2] = rng.uniform([0.46, -0.065], [0.555, 0.065])
        yaw = rng.uniform(-9, 9)
        a = np.deg2rad(yaw)
        box[3:] = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        self.layout = dict(box_x=box[0], box_y=box[1], yaw_deg=yaw)
        for i, name in enumerate(("maroon", "orange")):
            q = d.joint(f"bottle_{i + 1}_joint").qpos
            sign = (-1) ** (i + self.seed)
            for _ in range(500):
                q[:2] = rng.uniform([0.425, 0.125], [0.59, 0.28 if sign > 0 else 0.235])
                q[1] *= sign
                # Distance to the oriented outer rectangle, including bottle radius and clearance.
                gap = np.maximum(np.abs((q[:2] - box[:2]) @ rot) - [0.127, 0.091], 0)
                if np.linalg.norm(gap) > 0.071:
                    mj.mj_forward(self.sim.model, d)
                    axis = d.body(f"bottle_{i + 1}").xpos
                    clear = all(
                        np.linalg.norm(d.site("tcp_" + arm).xpos[:2] - axis[:2]) > 0.095 for arm in ("left", "right")
                    )
                    bid = d.body(f"bottle_{i + 1}").id
                    if clear and bid not in self.sim.model.geom_bodyid[d.contact.geom]:
                        break
            else:
                raise RuntimeError(f"No valid placement for {self.seed}")
            self.layout.update({name + "_x": q[0], name + "_y": q[1]})
        mj.mj_forward(self.sim.model, d)
        if d.ncon:
            raise RuntimeError(f"Initial contact for seed {self.seed}")


class TropicanaSweep(Sweep):
    scene = "ora_tropicana_scene"
    box_yaw_deg = 90
    separate_sides = False
    forward_range = (0.28, 0.36)
    tcp_clearance = 0.12
    credit_names = ("guava", "mixed_fruit")

    def place_box(self, d, rng):
        box = d.joint("bin_joint").qpos
        box[:2] = rng.uniform([0.46, -0.065], [0.555, 0.065])
        yaw = self.box_yaw_deg + rng.uniform(-5, 5)
        half = np.deg2rad(yaw) / 2
        box[3:] = [np.cos(half), 0, 0, np.sin(half)]
        self.layout = dict(box_x=box[0], box_y=box[1], yaw_deg=yaw)

    def randomize(self, d):
        # Discard the standalone simulator's random reset. Sample the box before the bottles.
        self.sim.reset(seed=0)
        assert self.sim.tropicana
        self.sim.layout_seed = self.seed
        rng = np.random.default_rng(self.seed)
        self.place_box(d, rng)
        cam = d.cam("top")
        focal = 360 / np.tan(np.deg2rad(self.sim.model.cam("top").fovy[0]) / 2)
        for _ in range(500):
            self.sim._spawn(rng, forward_range=self.forward_range)
            # Restrict both base and cap to Ora's cropped top observation, including radius.
            points = np.array([d.body(f"bottle_{i}").xpos.copy() for i in (1, 2)])
            if self.separate_sides and points[0, 1] * points[1, 1] >= 0:
                continue
            local = (np.vstack([points, points + [0, 0, 0.21]]) - cam.xpos) @ cam.xmat.reshape(3, 3)
            uv = local[:, :2] * focal / -local[:, 2, None]
            if np.any(uv < [-425, -305]) or np.any(uv > [425, 125]):
                continue
            tcp = np.array([d.site("tcp_" + arm).xpos[:2] for arm in ("left", "right")])
            if d.ncon or np.min(np.linalg.norm(points[:, None, :2] - tcp, axis=-1)) < self.tcp_clearance:
                continue
            # Reject a bottle hidden behind an arm even if it projects inside the frame.
            self.top.update_scene(d, camera="top")
            self.top.enable_segmentation_rendering()
            try:
                mask = self.top.render()[180:, 160:1120]
                ids = mask[:, :, 0][mask[:, :, 1] == mj.mjtObj.mjOBJ_GEOM]
                bodies = self.sim.model.geom_bodyid[ids]
            finally:
                self.top.disable_segmentation_rendering()
            if any(np.count_nonzero(bodies == d.body(f"bottle_{i}").id) < 4000 for i in (1, 2)):
                continue
            for name, q in self.sim.layout().items():
                self.layout.update(
                    {name + "_x": q[0], name + "_y": q[1], name + "_yaw_deg": np.rad2deg(2 * np.arctan2(q[6], q[3]))}
                )
            return
        raise RuntimeError(f"No visible layout for seed {self.seed}")


class ArmClearance(Exception):
    """The proposed chunk would violate the simulated arm clearance."""


class GuardedTropicanaSweep(TropicanaSweep):
    prompt = (
        "Stand both juice bottles upright side by side in the cardboard box, one at a time. "
        "Use the hand closest to each bottle. Keep the other arm still and clear. "
        "Grasp the middle, lift above the rim, lower into an empty half of the box and release. "
        "Lift the hand straight up and pull it back before reaching for the next bottle. Never cross arms."
    )
    clearance = 0.03

    def __init__(self, args):
        super().__init__(args)
        m = self.sim.model
        self.shadow = copy.copy(self.sim)
        self.shadow.data = mj.MjData(m)

        def geoms(side):
            return np.array(
                [
                    i
                    for i, b in enumerate(m.geom_bodyid)
                    if m.body(b).name.startswith(side + "_") and (m.geom_contype[i] or m.geom_conaffinity[i])
                ]
            )

        self.left, self.right = geoms("left"), geoms("right")
        if not self.left.size or not self.right.size:
            raise RuntimeError("Missing arm collision geometry")
        self.radius = m.geom_rbound[self.left, None] + m.geom_rbound[self.right] + self.clearance

    def check_distance(self, d):
        m = self.sim.model
        # Bounding spheres eliminate distant pairs before querying the mesh surfaces.
        delta = d.geom_xpos[self.left, None] - d.geom_xpos[self.right]
        near = np.einsum("ijk,ijk->ij", delta, delta) <= self.radius**2
        for i, j in zip(*np.nonzero(near)):
            a, b = int(self.left[i]), int(self.right[j])
            gap = mj.mj_geomDistance(m, d, a, b, self.clearance + 0.001, None)
            if not np.isfinite(gap) or gap < self.clearance:
                names = [m.body(m.geom_bodyid[g]).name for g in (a, b)]
                raise ArmClearance(f"{names[0]} / {names[1]} at {gap * 1000:.1f} mm")

    def check_plan(self, knots):
        mj.mj_copyData(self.shadow.data, self.sim.model, self.sim.data)
        tail = self.tail
        for tick, goal in enumerate(knots, len(self.commands) + 1):
            self._advance(self.shadow, tail, goal, tick / 30, self.check_distance)
            tail = goal


class FixedBoxSim(BottleSim):
    """A kinematic box has no free joint. Contacts still act on the bottles and robot."""

    @staticmethod
    def load_model(root):
        scene = ET.parse(root / "scene.xml")
        compiler = scene.find("compiler")
        compiler.set("meshdir", str((root / compiler.get("meshdir")).resolve()))
        compiler.set("texturedir", str(root.resolve()))
        box = scene.find(".//body[@name='bin_container']")
        box.remove(box.find("freejoint[@name='bin_joint']"))
        box.set("mocap", "true")
        for key in scene.iter("key"):
            # In this scene the bin is the first free joint. Preserve the original arm home.
            q = key.get("qpos").split()
            if q[:7] != (box.get("pos") + " " + box.get("quat")).split():
                raise ValueError("Unexpected Tropicana home configuration")
            key.set("qpos", " ".join(q[7:]))
        return mj.MjModel.from_xml_string(ET.tostring(scene.getroot(), encoding="unicode"))

    def reset(self, seed=None):
        # The station samples the layout once, after resetting the arm keyframe.
        super().reset(seed=0)


class FixedBoxSweep(GuardedTropicanaSweep):
    simulation = FixedBoxSim
    separate_sides = True
    box_x_range = (0.45, 0.61)
    prompt = (
        "Stand both Tropicana bottles upright inside the cardboard box, one at a time. "
        "Approach each bottle from above with the hand on its side and grasp the body securely. "
        "Lift straight up until the bottom of the bottle clears the rim. Keep it upright as you move "
        "it over the opening. Lower it gently until it rests on the bottom of the box, then release "
        "and lift the gripper straight up. Place the second bottle beside the first without tipping either one."
    )

    def place_box(self, d, rng):
        x = rng.uniform(*self.box_x_range)
        z = d.geom("table_plane").xpos[2] + self.sim.model.geom("table_plane").size[2]
        d.mocap_pos[0] = [x, 0, z]
        d.mocap_quat[0] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
        self.layout = dict(box_x=x, box_y=0.0, box_z=z, yaw_deg=90.0)


class PlacementZone(ArmClearance):
    """The proposed chunk crosses the box center plane."""


class ZonedTropicanaSweep(GuardedTropicanaSweep):
    separate_sides = True
    prompt = (
        "Place both Tropicana bottles upright inside the cardboard box, one at a time. "
        "Use the left arm to pick up the leftmost bottle and place it in the LEFT HALF of the box. "
        "Retract the left arm completely. Then use the right arm to pick up the rightmost bottle "
        "and place it in the RIGHT HALF of the box. Keep the bottles vertical throughout. "
        "Keep each arm on its own side of the workspace. Never cross arms."
    )

    def check_distance(self, d):
        super().check_distance(d)
        box = d.body("bin_container")
        # The long local X axis points toward image left at 90 degrees yaw.
        axis = box.xmat.reshape(3, 3)[:2, 0]
        if axis[1] < 0:
            axis = -axis
        for arm, sign in (("left", 1), ("right", -1)):
            tcp = d.site("tcp_" + arm).xpos
            if sign * ((tcp[:2] - box.xpos[:2]) @ axis) < 0:
                raise PlacementZone(f"{arm} gripper crossed box center")
        # Check the carried bottle as well. A tilted grasp can offset it from the TCP.
        for bottle in self.reward.bottles:
            body = d.body(bottle.id)
            rel = (body.xpos - box.xpos) @ box.xmat.reshape(3, 3)
            if abs(rel[0]) > 0.127 or abs(rel[1]) > 0.091:
                continue
            side = (body.xpos[:2] - box.xpos[:2]) @ axis
            opposite = 0 if side < 0 else 1
            tips = self.reward.tips[opposite]
            for a, b in self.sim.model.geom_bodyid[d.contact.geom]:
                if (a == body.id and b in tips) or (b == body.id and a in tips):
                    raise PlacementZone(f"{self.reward.arms[opposite]} fingers on bottle over opposite half")


class VerticalTropicanaSweep(TropicanaSweep):
    box_yaw_deg = 0


class WideTropicanaSweep(VerticalTropicanaSweep):
    """Original distribution retained for resuming the first run."""

    forward_range = None
    tcp_clearance = 0.095


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def publish(args, rows, status, **current):
    root = args.out
    stats = {}
    if rows:
        for key in SCORES:
            v = np.array([r[key] for r in rows])
            stats[key] = dict(mean=v.mean(), std=v.std(), nonzero=int(np.count_nonzero(v)))
    wins = sum(r["success"] for r in rows)
    data = dict(
        status=status,
        total=len(args.seeds),
        completed=len(rows),
        wins=wins,
        sr=wins / len(rows) if rows else None,
        stats=stats,
        rows=rows,
        **current,
    )
    atomic(root / "progress.json", json.dumps(data).encode())


def montage(images):
    return np.vstack([images[0], cv2.resize(np.hstack(images[1:]), (960, 270), interpolation=cv2.INTER_AREA)])


def preview(root, frame):
    atomic(root / "live.jpg", cv2.imencode(".jpg", frame[:, :, ::-1])[1].tobytes())


async def episode(args, st, rows, folder):
    root = args.out
    start = time.monotonic()
    obs = st.capture()
    frame = montage(obs["images"])
    preview(root, frame)
    publish(args, rows, "Connecting" if args.url else "Smoke", seed=st.seed)
    reason = "time_limit"
    blocked = ""
    async with AsyncExitStack() as stack:
        if args.url:
            async with asyncio.timeout(60):
                client = await stack.enter_async_context(StreamingPolicyClient(args.url, robot_id="sim-bottles"))
            await client.start(
                st.prompt,
                sampling=PRESETS["real"]["decode"],
                seed=42,
                camera_shapes=[list(im.shape) for im in obs["images"]],
            )
        tmp = folder / "partial.mp4"
        video = stack.enter_context(
            subprocess.Popen(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "960x810",
                    "-r",
                    "6",
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "22",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(tmp),
                ],
                stdin=subprocess.PIPE,
            )
        )
        video.stdin.write(frame.tobytes())
        for k in range(270 if args.url else 3):
            if args.url:
                turn = await client.act(obs["images"], obs["state"])
                if turn.actions is None:
                    reason = turn.close_reason or "episode_closed"
                    if not k:
                        raise RuntimeError(reason)
                    break
                actions = turn.actions
            else:
                actions = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 0], (5, 2)).astype(float)
            try:
                m = st.execute(actions, None, None)
            except ArmClearance as exc:
                reason = "placement_zone" if isinstance(exc, PlacementZone) else "arm_clearance"
                blocked = str(exc)
                print("Rejected chunk", k + 1, blocked)
                preview(root, frame)
                if not st.actions:
                    m = dict.fromkeys((*SCORES, "penalty", "tips", "falls", "settled_bottles", "sim_seconds"), 0)
                    m.update(success=False, box_moved=False)
                break
            obs = st.capture()
            frame = montage(obs["images"])
            video.stdin.write(frame.tobytes())
            if k % 3 == 0 or m["success"]:
                preview(root, frame)
                publish(
                    args,
                    rows,
                    "Running",
                    seed=st.seed,
                    seconds=m["sim_seconds"],
                    current={key: m[key] for key in SCORES},
                )
            if k % 30 == 0:
                print(
                    f"{len(rows) + 1}/{len(args.seeds)} seed {st.seed}  {m['sim_seconds']}s",
                    *(m[key] for key in SCORES),
                )
            if m["success"]:
                reason = "success"
                break
    if video.returncode:
        raise RuntimeError("Video encoding failed")
    tmp.replace(folder / "rollout.mp4")
    series = {
        key: [r[key] for r in st.reward.history] for key in (st.reward.history[0] if st.reward.history else SCORES)
    }
    poses = np.asarray(st.poses)
    if isinstance(st, FixedBoxSweep):
        # Restore the seven box coordinates expected by the original scene's replay tools.
        d = st.sim.data
        box = np.concatenate((d.mocap_pos[0], d.mocap_quat[0]))
        poses = np.column_stack((np.broadcast_to(box, (len(poses), 7)), poses))
    np.savez_compressed(
        folder / "trace.npz",
        qpos=poses,
        actions=np.asarray(st.actions).reshape(-1, 5, 20),
        commands=np.asarray(st.commands).reshape(-1, 14),
        inside=np.asarray(st.inside).reshape(-1, 2),
        rewards=st.rewards,
        **series,
    )
    keys = (*SCORES, "penalty", "tips", "falls", "box_moved", "settled_bottles", "success", "sim_seconds")
    row = dict(
        seed=st.seed, **{key: m[key] for key in keys}, stop=reason, wall=round(time.monotonic() - start, 2), **st.layout
    )
    if args.guarded or args.zoned:
        row["blocked_pair"] = blocked
    atomic(folder / "result.json", json.dumps(row, indent=2).encode())
    return row


async def run(args):
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    if args.fixed_box:
        args.guarded = True
    station = TropicanaSweep if args.tropicana else Sweep
    if args.guarded or args.zoned:
        if not args.tropicana:
            raise ValueError("--guarded requires --tropicana")
        station = ZonedTropicanaSweep if args.zoned else GuardedTropicanaSweep
        if args.fixed_box:
            station = FixedBoxSweep
    elif args.tropicana and args.wide:
        station = WideTropicanaSweep
    elif args.tropicana and args.vertical:
        station = VerticalTropicanaSweep
    args.seeds = range(2000, 2050) if args.tropicana else SEEDS
    config = dict(
        prompt=station.prompt,
        model="ora-fp8-main" if args.url else args.mode,
        sampling=PRESETS["real"]["decode"],
        policy_seed=42,
        seeds=list(args.seeds),
        version=1,
    )
    if args.tropicana:
        config.update(scene=station.scene, box_yaw_limit_deg=5, max_chunks=270)
        if station.forward_range:
            config.update(version=2, forward_range_m=list(station.forward_range), tcp_clearance_m=station.tcp_clearance)
        if station.box_yaw_deg:
            config.update(version=3, box_yaw_center_deg=station.box_yaw_deg)
    if args.guarded or args.zoned:
        config.update(version=4, arm_clearance_m=station.clearance)
    if args.zoned:
        config.update(version=5, placement_zone="box_long_axis", one_bottle_per_side=True)
    if args.fixed_box:
        config.update(
            version=7,
            fixed_box=True,
            box_x_range_m=list(station.box_x_range),
            box_y_m=0,
            box_yaw_limit_deg=0,
            placement_zone=False,
            one_bottle_per_side=True,
        )
    manifest = root / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Choose a separate output directory for each configuration")
    atomic(manifest, json.dumps(config, indent=2).encode())
    args.seed, args.task = args.seeds.start, None
    st = station(args)
    rows = []
    try:
        if args.mode == "check":
            grid = []
            layouts = []
            for seed in args.seeds:
                st.reset(seed, None)
                layouts.append(dict(seed=seed, **st.layout))
                if args.zoned or args.fixed_box:
                    st.check_distance(st.sim.data)
                    assert st.layout["guava_y"] * st.layout["mixed_fruit_y"] < 0
                if args.tropicana and station.forward_range:
                    for bottle in st.reward.bottles:
                        dx = bottle.xpos[0] - st.sim.data.body("left_base").xpos[0]
                        assert station.forward_range[0] <= dx <= station.forward_range[1], seed
                mj.mj_step(st.sim.model, st.sim.data, nstep=250)
                assert all(b.xmat[8] > 0.999 and abs(b.xpos[2] - 0.75) < 0.002 for b in st.reward.bottles), seed
                assert np.linalg.norm(st.reward.box.xpos[:2] - st.reward.origin) < 0.001
                grid.append(cv2.resize(st.views()[0], (240, 135)))
            preview(root, np.vstack([np.hstack(grid[i : i + 10]) for i in range(0, len(args.seeds), 10)]))
            atomic(root / "layouts.json", json.dumps(layouts, indent=2).encode())
            print(len(args.seeds), "stable layouts")
            return
        for seed in args.seeds if args.url else args.seeds[:1]:
            folder = root / str(seed)
            folder.mkdir(exist_ok=True)
            if all((folder / f).is_file() for f in ("result.json", "trace.npz", "rollout.mp4")):
                row = json.loads((folder / "result.json").read_text())
            else:
                st.reset(seed, None)
                row = await episode(args, st, rows, folder)
            rows.append(row)
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
            atomic(root / "scores.csv", buf.getvalue().encode())
            publish(args, rows, "Saved")
            print("Saved", seed, "SR", sum(r["success"] for r in rows), "/", len(rows), row["stop"])
        publish(args, rows, "Complete" if args.url else "Smoke only")
    except BaseException as exc:
        publish(args, rows, f"Stopped ({type(exc).__name__})", seed=st.seed)
        raise
    finally:
        st.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    legacy = p.add_mutually_exclusive_group()
    legacy.add_argument("--fixed-box", action="store_true")
    legacy.add_argument("--zoned", action="store_true")
    legacy.add_argument("--guarded", action="store_true")
    legacy.add_argument("--wide", action="store_true")
    legacy.add_argument("--vertical", action="store_true")
    p.add_argument("--tropicana", action="store_true")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--url")
    mode.add_argument("--mode", choices=["smoke", "check"])
    asyncio.run(run(p.parse_args()))
