"""SpongeBench-30 v1. All policy calls use the simulation client, never motor drivers."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import zipfile
from types import SimpleNamespace

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from ora.playground.stations.yam_sponge import AnchoredSpongeStation
from scripts.real2sim import sponge_infer as client
from scripts.real2sim.sponge import ROOT, SCENE, TABLE, AnchoredSpongeSim, R, poses
from scripts.real2sim.sponge_reward import PROMPT, TASK, SpongeReward
from scripts.real2sim.sponge_starts import BASE, CORNERS, MarkedStarts, inside

DEFAULT_OUT = ROOT / "outputs" / "spongebench-30-v1"
OUT = Path(os.environ.get("SPONGEBENCH_OUT", DEFAULT_OUT))
FROZEN = SCENE / "spongebench-30-v1.json"
GALLERY = ROOT / "outputs/sponge-mixed-starts/scenes.json"
# Number of balls on the left and right of the box, in evaluation order.
SUITES = dict(
    A=[(2, 2)] * 6,
    B=[(2, 2)] * 6,
    C=[(1, 3)] * 3,
    D=[(3, 1)] * 3,
    E=[(2, 2)] * 3,
    F=[(2, 3), (3, 2), (2, 3)],
    G=[(3, 3)] * 3,
    H=[(2, 4), (4, 2), (2, 4)],
)
TRACE = os.getenv("SPONGEBENCH_TRACE") == "1"
MODELS = {
    "base": (18232, "85912ff233e3101fd32b92c773e9b238399a8637ac2651e601d552ccfa9c077c"),
    "update6": (18234 if TRACE else 18202, "efab23d5506798c0cded5b6f93534ba39e0f659d6c6eae24421237ba5940e473"),
}


def sample(mapper, suite, left, right, seed):
    rng = np.random.default_rng(seed)
    q, _ = poses(mapper.start)
    poly = mapper.xy["box"]
    z = TABLE + R + 0.0001
    for attempt in range(500):
        yaw = mapper.start["box_xy_yaw"][2] + rng.uniform(-0.05, 0.05)
        axes = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
        footprint = CORNERS @ axes.T
        lo, hi = poly.min(0) - footprint.min(0), poly.max(0) - footprint.max(0)
        if np.any(lo >= hi):
            continue
        center = rng.uniform(lo, hi)
        corners = center + footprint
        if not inside(poly, corners) or (corners > mapper.hi).any() or (corners < mapper.lo).any():
            continue
        q[:2] = center
        q[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        points = []
        # Alternate the missing center between sides. Sample dense sides first.
        sides = ["left"] * left + ["right"] * right
        indices = sorted(range(len(sides)), key=lambda i: -sides.count(sides[i]))
        coords = {}
        missing = (0 if seed % 2 else left) if suite == "B" else -1
        for i in indices:
            area = mapper.xy[sides[i]]
            pts = rng.uniform(area.min(0), area.max(0), (1500, 2))
            pts = pts[(pts[:, 0] <= 0.802) & (pts + R <= mapper.hi).all(1) & (pts - R >= mapper.lo).all(1)]
            pts = pts[np.linalg.norm(np.maximum(abs((pts - center) @ axes) - BASE, 0), axis=1) >= R + 0.012]
            if points:
                dist = np.linalg.norm(pts[:, None, :] - np.array(points), axis=2)
                pts = pts[dist.min(1) >= (0.072 if suite == "E" else 0.079)]
            if suite == "E" and i in (1, 3):
                pts = pts[np.linalg.norm(pts - coords[i - 1], axis=1) <= 0.084]
            pix = mapper.project(np.c_[pts, np.full(len(pts), z)])
            for xy, uv in zip(pts, pix):
                if not inside(area, [xy]):
                    continue
                if i == missing:
                    if uv[1] >= 178:
                        continue
                elif suite == "A":
                    if mapper.crop_gap(np.r_[xy, z]) < 12:
                        continue
                elif uv[1] < 183:
                    continue
                coords[i] = xy
                points.append(xy)
                break
            else:
                break
        if len(points) != len(sides):
            continue
        xyz = np.array([[*coords[i], z] for i in range(len(sides))])
        rot = np.roll(Rotation.random(len(sides), random_state=rng).as_quat(), 1, axis=1)
        return np.r_[q[:23], np.c_[xyz, rot].ravel()], yaw
    raise ValueError(f"No feasible placement for {suite} seed {seed}")


PHYSICS = os.getenv("SPONGEBENCH_PHYSICS", "v1")
V2 = PHYSICS in ("v2", "v2-fixed")
FREE_BOX = PHYSICS == "v2"
if V2:
    if OUT.name != f"spongebench-30-{PHYSICS}":
        raise ValueError("Use a separate output directory for each physics version")
elif PHYSICS != "v1" or OUT.name.startswith("spongebench-30-v2"):
    raise ValueError("Incompatible physics and output directory")
PROFILES = json.loads((SCENE / "hold_ticks.json").read_text()) if V2 else None


class BenchSim(AnchoredSpongeSim):
    free_box = FREE_BOX

    def spawn(self, seed):
        q = np.asarray(self.layouts[seed]["qpos"])
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        if V2:
            from scripts.real2sim.sponge_calibrate import gains
            gains(m, 0.6)
        if self.free_box:
            d.qpos[:] = q
        else:
            d.mocap_pos[0], d.mocap_quat[0] = q[:3], q[3:7]
            d.qpos[:] = q[7:]
        d.ctrl[:] = poses(self.starts[0])[1]
        for side in (() if V2 else ("left", "right")):
            m.actuator_biasprm[m.actuator(side + "_joint4").id, 2] = -1.0
        mj.mj_forward(m, d)
        self.layout_seed = seed
        if set(self.ids).intersection(m.geom_bodyid[d.contact.geom].flat) or any(self.inside()):
            raise ValueError(f"Unexpected contact at seed {seed}")
        np.testing.assert_allclose(self.trace_pose(), q, atol=1e-10, rtol=0)


class BenchReward(SpongeReward):
    def __init__(self, sim):
        super().__init__(sim, timed=len(sim.ids) == 4)
        self.placed_at = [None] * len(sim.ids)

    def score(self, inside, seconds):
        if len(inside) != len(self.placed_at):
            raise ValueError("Wrong number of ball flags")
        if self.timed:
            return super().score(inside, seconds)
        for i, present in enumerate(inside):
            if not present:
                self.placed_at[i] = None
            elif self.placed_at[i] is None:
                self.placed_at[i] = float(seconds)
        return dict(
            reward=sum(inside) / len(inside),
            success=all(inside),
            balls_inside=sum(inside),
            credit=[float(x) / len(inside) for x in inside],
            placement_seconds=list(self.placed_at),
        )


class BenchStation(AnchoredSpongeStation):
    scorer = BenchReward
    recorder = None

    def __init__(self, rows):
        n = rows[0]["total"]
        self.simulation = type(
            "BenchModel",
            (BenchSim,),
            dict(
                names=tuple(f"ball_{i + 1}" for i in range(n)), layouts={r["seed"]: r for r in rows if r["total"] == n}
            ),
        )
        self.credit_names = tuple(f"ball_{i + 1}_credit" for i in range(n))
        super().__init__(SimpleNamespace(seed=rows[0]["seed"], task=TASK))

    def reset(self, seed, task, variant=None):
        self.hold_profile = PROFILES[int(seed) % len(PROFILES)] if V2 else None
        return super().reset(seed, task, variant)

    def karma_observation(self):
        obs = super().karma_observation()
        if self.recorder:
            self.recorder([obs[k] for k in ("top_cam", "left_cam", "right_cam")])
        return obs


def generate():
    source = json.loads(GALLERY.read_text())
    mapper = MarkedStarts(AnchoredSpongeSim(), source["marks"])
    prior = np.array([s["qpos"] for s in source["scenes"]])
    rows = []
    for suite, counts in SUITES.items():
        for k, (left, right) in enumerate(counts, 1):
            seed = 3001001 + len(rows)
            q, yaw = sample(mapper, suite, left, right, seed)
            if len(q) == prior.shape[1] and np.any(np.all(np.isclose(q, prior), axis=1)):
                raise RuntimeError("Duplicate gallery layout")
            xyz = q[23:].reshape(-1, 7)[:, :3]
            uv = mapper.project(xyz)
            visible = int(((uv >= [160, 180]) & (uv < [1120, 720])).all(1).sum())
            if visible != (3 if suite == "B" else len(xyz)):
                raise ValueError("Visibility mismatch")
            rows.append(
                dict(
                    id=f"{suite}{k}",
                    episode=len(rows) + 1,
                    suite=suite,
                    left=left,
                    right=right,
                    total=left + right,
                    seed=seed,
                    visible=visible,
                    box_yaw=yaw,
                    pixels=uv.tolist(),
                    qpos=q.tolist(),
                )
            )
            print(rows[-1]["id"], seed, visible, flush=True)
    return dict(
        version="SpongeBench-30 v1",
        marks=source["marks"],
        scenes=rows,
        prompt=PROMPT,
        context=65536,
        seconds=60,
        hz=30,
        horizon=5,
        recovery=False,
        temperatures=dict(text=0.1, action=0.6),
        scene_sha256=hashlib.sha256((SCENE / "scene.xml").read_bytes()).hexdigest(),
    )


def stations(rows):
    for n in (4, 5, 6):
        group = [r for r in rows if r["total"] == n]
        if not group:
            continue
        st = BenchStation(group)
        try:
            for r in group:
                yield st, r
        finally:
            st.close()


def build():
    OUT.mkdir(exist_ok=True, parents=True)
    f = OUT / "scenes.json"
    data = json.loads(FROZEN.read_text())
    if f.exists() and f.read_bytes() != FROZEN.read_bytes():
        raise ValueError("Refusing to overwrite a different benchmark")
    if data["scene_sha256"] != hashlib.sha256((SCENE / "scene.xml").read_bytes()).hexdigest():
        raise ValueError("Calibrated model changed")
    (OUT / "starts").mkdir(exist_ok=True)
    for st, r in stations(data["scenes"]):
        st.reset(r["seed"], TASK)
        st.guard.check(st.sim.data)
        views = st.views()
        st.top.update_scene(st.sim.data, camera="top")
        raw = st.top.render()
        np.testing.assert_array_equal(raw[180:, 160:1120], views[0])
        for label, img in zip(("full", "top", "left", "right"), [raw, *views]):
            (OUT / "starts" / f"{r['id']}-{label}.jpg").write_bytes(client.encode_jpeg_rgb(img, 85))
        st.check_plan([st.tail] * 5)
        print("Validated", r["id"], st.sim.model.nq, flush=True)
    if not f.exists():
        f.write_bytes(FROZEN.read_bytes())
        (OUT / "scenes.sha256").write_text(hashlib.sha256(f.read_bytes()).hexdigest() + "  scenes.json\n")

    with zipfile.ZipFile(OUT / "starts.zip", "w") as z:
        for path in [f, OUT / "scenes.sha256", *sorted((OUT / "starts").glob("*.jpg"))]:
            z.write(path, path.relative_to(OUT))


def record(st, row, folder, model):
    """Capture the three policy views together at the 6 Hz observation cadence."""
    name = row["id"]
    video = folder / (name + ".part.mp4")
    proc = subprocess.Popen(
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
            "1280x900",
            "-r",
            "30" if V2 else "6",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(video),
        ],
        stdin=subprocess.PIPE,
    )
    frame = np.full((900, 1280, 3), (14, 24, 33), np.uint8)

    last_tick = 0

    def capture(views):
        nonlocal last_tick
        if V2:
            for _ in range(len(st.commands) - last_tick):
                proc.stdin.write(frame.tobytes())
            last_tick = len(st.commands)
        frame[:540, 160:1120], frame[540:, :640], frame[540:, 640:] = views
        frame[:540, :160] = (14, 24, 33)
        for i, label in enumerate(
            (
                model.upper(),
                name,
                f"{len(st.commands) / 30:.1f} s",
                f"{sum(st.inside[-1]) if st.inside else 0}/{row['total']} inside",
            )
        ):
            cv2.putText(
                frame, label, (12, 180 + i * 44), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (120, 233, 211), 1, cv2.LINE_AA
            )
        tmp = folder / (name + ".tmp.jpg")
        cv2.imwrite(str(tmp), cv2.cvtColor(frame,cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY,83])
        tmp.replace(folder / (name + ".part.jpg"))
        if not V2:
            proc.stdin.write(frame.tobytes())

    stage = folder / "pending"
    stage.mkdir(exist_ok=True)
    text_file = folder / (name + ".jsonl")
    if TRACE:
        text_file.write_text("")

        def record_turns(response):
            event = dict(model=model, scene=name, seed=row["seed"], episode=row["episode"],
                         request=response["observation_seq"], tick=len(st.commands),
                         sim_seconds=round(len(st.commands)/30, 3), done=response.get("done", False),
                         latency_ms=response.get("latency_ms"), turns=response["ora_turns"])
            with text_file.open("a") as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")

        st.record_turns = record_turns
    st.recorder = capture
    try:
        with proc:
            result = client.episode(st, row["episode"], stage, True, 60, False, row)
            capture(st.views())
            if V2:
                proc.stdin.write(frame.tobytes())
    finally:
        st.recorder = None
        st.record_turns = None
    if TRACE:
        requests = [json.loads(line) for line in text_file.read_text().splitlines()]
        assert [r["request"] for r in requests] == list(range(result["physics_requests"]))
        result["text_turns"] = sum(bool(t["text"]) for r in requests for t in r["turns"])
        result["trace_file"] = text_file.name
    if proc.returncode:
        raise RuntimeError("Video encoding failed")
    ep = f"ep-{row['episode']}"
    trace = stage / ep / "trace.npz"
    with np.load(trace, allow_pickle=False) as a:
        np.testing.assert_allclose(a["qpos"][0], row["qpos"], atol=1e-9, rtol=0)
        if len(a["commands"]) != result["frames"] or not np.isfinite(a["qpos"]).all():
            raise RuntimeError("Invalid saved trajectory")
    result.update(
        model=model,
        id=name,
        suite=row["suite"],
        total=row["total"],
        completion_s=result["sim_seconds"] if result["success"] else None,
        temporal_reward=result["reward"] if row["total"] == 4 else None,
        arm_stop=result["stop"] == "arm_clearance",
    )
    video.replace(folder / (name + ".mp4"))
    (folder / ep).mkdir(exist_ok=True)
    trace.replace(folder / ep / "trace.npz")
    client.write_json(folder / ep / "result.json", result)
    client.index_results(folder)
    return result


def aggregate(rows):
    n = len(rows)
    wins = [r for r in rows if r["success"]]
    four = [r["temporal_reward"] for r in rows if r["total"] == 4]
    return dict(
        n=n,
        wins=len(wins),
        sr=len(wins) / n if n else None,
        strict_sr=sum(r["strict_success"] for r in rows) / n if n else None,
        balls=sum(r["count"] for r in rows),
        available=sum(r["total"] for r in rows),
        placement_rate=np.mean([r["placement_rate"] for r in rows]) if n else None,
        temporal_reward=np.mean(four) if four else None,
        completion_s=np.mean([r["completion_s"] for r in wins]) if wins else None,
        box_contact_rate=sum(r["box_touch_ticks"] > 0 for r in rows) / n if n else None,
        arm_stops=sum(r["arm_stop"] for r in rows),
    )


def report(root, layouts):
    results = {}
    summary = {}
    for model in MODELS:
        results[model] = {}
        for row in layouts:
            path = root / model / f"ep-{row['episode']}" / "result.json"
            if path.exists():
                r = json.loads(path.read_text())
                if r["layout"] != row or r["model"] != model or r["prompt"] != PROMPT:
                    raise ValueError(f"Incompatible saved trial {path}")
                results[model][row["id"]] = r
        rows = list(results[model].values())
        summary[model] = dict(
            all=aggregate(rows), suites={k: aggregate([r for r in rows if r["suite"] == k]) for k in SUITES}
        )
    pairs = []
    for row in layouts:
        a, b = [results[m].get(row["id"]) for m in MODELS]
        rec = {k: row[k] for k in ("id", "suite", "seed", "left", "right", "total", "visible")}
        for m, r in zip(MODELS, [a, b]):
            for k in (
                "success",
                "strict_success",
                "count",
                "placement_rate",
                "temporal_reward",
                "stop",
                "completion_s",
                "sim_seconds",
                "wall_seconds",
                "box_touch_ticks",
                "both_hands_ticks",
                "arm_stop",
            ):
                rec[m + "_" + k] = r[k] if r else None
        rec["outcome"] = (
            ("tie" if a["success"] == b["success"] else "base" if a["success"] else "update6") if a and b else ""
        )
        pairs.append(rec)
    summary["paired"] = {x: sum(p["outcome"] == x for p in pairs) for x in ("base", "update6", "tie")}
    client.write_json(root / "summary.json", summary)
    tmp = root / "paired.tmp"
    with tmp.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=pairs[0])
        writer.writeheader()
        writer.writerows(pairs)
    tmp.replace(root / "paired.csv")
    return results


def manifest():
    f = OUT / "scenes.json"
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    if f.read_bytes() != FROZEN.read_bytes() or digest != (OUT / "scenes.sha256").read_text().split()[0]:
        raise ValueError("Scene checksum mismatch")
    data = json.loads(f.read_text())
    if (
        data["prompt"] != PROMPT
        or data["scene_sha256"] != hashlib.sha256((SCENE / "scene.xml").read_bytes()).hexdigest()
    ):
        raise ValueError("Unexpected task prompt or scene model")
    rows = data["scenes"]
    if [(r["suite"], r["left"], r["right"]) for r in rows] != [(k, *v) for k, values in SUITES.items() for v in values]:
        raise ValueError("Unexpected suite composition")
    return rows, digest


def evaluate(model):
    import fcntl

    rows, digest = manifest()
    lock = (DEFAULT_OUT / "bench.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    port, weight_hash = MODELS[model]
    client.URL = f"http://127.0.0.1:{port}"
    health = client.request("/health")
    for k, v in dict(status="ok", horizon=5, control_hz=30, action_temperature=0.6, text_temperature=0.1).items():
        if health.get(k) != v:
            raise RuntimeError(health)
    if TRACE and health.get("ora_text_trace") != 1:
        raise RuntimeError("Ora text capture is disabled")
    folder = OUT / model
    folder.mkdir(exist_ok=True)
    config = dict(
        model=model,
        physics=PHYSICS,
        fixed_box=not FREE_BOX,
        gain_scale=0.6 if V2 else None,
        hold_profiles=PROFILES,
        expected_weight_sha256=weight_hash,
        manifest_sha256=digest,
        health=health,
        port=port,
        started=time.time(),
        mujoco=mj.__version__,
    )
    client.write_json(folder / "config.json", config)
    saved = report(OUT, rows)[model]
    remaining = [r for r in rows if r["id"] not in saved]
    for st, r in stations(remaining):
        print(model, r["id"], flush=True)
        result = record(st, r, folder, model)
        report(OUT, rows)
        print("Saved", r["id"], result["stop"], flush=True)
    client.request("/reset", {})
    print("Completed", model, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "report", *MODELS])
    action = parser.parse_args().action
    if action == "build":
        build()
    elif action == "report":
        report(OUT, manifest()[0])
    else:
        evaluate(action)
