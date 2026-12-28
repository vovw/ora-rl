"""Render four-ball MuJoCo starts from the saved D435 polygons. No policy or hardware."""

import argparse
import csv
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco as mj
import numpy as np

from ora.playground.stations.yam_sponge import TASK, make
from ora.robot.protocol import encode_jpeg_rgb
from scripts.real2sim.sponge import ROOT, SCENE, TABLE, R, poses

MARGIN = 10
BASE = np.array([0.1265, 0.09])
CORNERS = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) * BASE
OUTPUT = ROOT / "outputs" / "sponge-crop-starts"


def inside(poly, points):
    return all(cv2.pointPolygonTest(poly.astype("f"), tuple(map(float, p)), False) >= 0 for p in points)


class MarkedStarts:
    def __init__(self, sim, marks):
        if marks["size"] != [1280, 720] or sorted(a["kind"] for a in marks["regions"]) != ["box", "left", "right"]:
            raise ValueError("Expected a box and one region per side on the full D435 frame.")
        self.raw = {a["kind"]: np.array(a["points"], float) for a in marks["regions"]}
        self.start = sim.starts[marks["episode"] - 1]
        camera = sim.data.cam("top")
        self.rot = camera.xmat.reshape(3, 3).copy()
        self.eye = camera.xpos.copy()
        intrinsics = json.loads((SCENE / "lenses.json").read_text())["top"]["raw_rgb"]
        self.origin = np.array([intrinsics["cx"], intrinsics["cy"]])
        self.focal = np.array([intrinsics["fx"], -intrinsics["fy"]])
        self.xy = {}
        for k, poly in self.raw.items():
            rays = np.c_[(poly - self.origin) / self.focal, -np.ones(len(poly))] @ self.rot.T
            z = TABLE + 0.0001 if k == "box" else TABLE + R + 0.0001
            self.xy[k] = (self.eye + rays * ((z - self.eye[2]) / rays[:, 2:]))[:, :2]
        yaw = self.start["box_xy_yaw"][2]
        self.axes = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        self.foot = CORNERS @ self.axes.T
        g = sim.model.geom("table_plane")
        self.lo = g.pos[:2] - g.size[:2]
        self.hi = g.pos[:2] + g.size[:2]

    def project(self, xyz):
        p = (xyz - self.eye) @ self.rot
        return self.origin + self.focal * p[:, :2] / (-p[:, 2:])

    def crop_gap(self, xyz):
        # Tangents from the camera to a sphere give its exact pinhole image bounds.
        p = (xyz - self.eye) @ self.rot
        z = -p[2]
        denom = z * z - R * R
        mid = self.origin + self.focal * p[:2] * z / denom
        half = abs(self.focal) * R * np.sqrt(denom + p[:2] ** 2) / denom
        return min(*(mid - half - [160, 180]), *([1120, 720] - mid - half))

    def sample(self, seed):
        rng = np.random.default_rng(seed)
        q, ctrl = poses(self.start, rng)
        poly = self.xy["box"]
        for _ in range(2000):
            center = rng.uniform(poly.min(0) - self.foot.min(0), poly.max(0) - self.foot.max(0))
            corners = center + self.foot
            if inside(poly, corners) and (corners <= self.hi).all() and (corners >= self.lo).all():
                break
        else:
            raise ValueError("No feasible box pose")
        q[:2] = center
        balls = q[23:].reshape(4, 7)
        for i, k in enumerate(["left", "left", "right", "right"]):
            poly = self.xy[k]
            for _ in range(2000):
                p = rng.uniform(poly.min(0), poly.max(0))
                if not inside(poly, [p]) or p[0] > 0.802 or (p + R > self.hi).any() or (p - R < self.lo).any():
                    continue
                if np.linalg.norm(np.maximum(abs((p - center) @ self.axes) - BASE, 0)) < R + 0.012:
                    continue
                if np.any(np.linalg.norm(balls[:i, :2] - p, axis=1) < 2 * R + 0.010):
                    continue
                if self.crop_gap(np.r_[p, balls[i, 2]]) < MARGIN + 2:
                    continue
                balls[i, :2] = p
                break
            else:
                raise ValueError(f"No collision-free placement for ball {i + 1} on seed {seed}")
        return q, ctrl

    def place(self, sim, seed):
        q, ctrl = self.sample(seed)
        m, d = sim.model, sim.data
        mj.mj_resetData(m, d)
        if m.body_mocapid[m.body("bin_container").id] >= 0:
            d.mocap_pos[0], d.mocap_quat[0] = q[:3], q[3:7]
            d.qpos[:] = q[7:]
        else:
            d.qpos[:] = q
        d.ctrl[:] = ctrl
        mj.mj_forward(m, d)
        if set(sim.ids).intersection(m.geom_bodyid[d.contact.geom].flat) or any(sim.inside()):
            raise ValueError(f"Unexpected initial contact in seed {seed}")
        return q


def render(source, out):
    cv2.setNumThreads(1)
    marks = json.loads(source.read_text())
    out.mkdir(parents=True, exist_ok=True)
    st = make(SimpleNamespace(seed=0, task=TASK, fixed_box=True))
    rows = []
    try:
        s = st.sim
        mapper = MarkedStarts(s, marks)
        for side in ("left", "right"):
            s.model.actuator_biasprm[s.model.actuator(side + "_joint4").id, 2] = -1.0
        for seed in range(100):
            q = mapper.place(s, seed)
            st.guard.check(s.data)
            dirpath = out / f"scene-{seed + 1:03d}"
            dirpath.mkdir(exist_ok=True)
            top, left, right = st.views()
            st.top.update_scene(s.data, camera="top")
            full = st.top.render().copy()
            np.testing.assert_array_equal(full[180:, 160:1120], top)
            for name, frame in [("full", full), ("top", top), ("left", left), ("right", right)]:
                (dirpath / (name + ".jpg")).write_bytes(encode_jpeg_rgb(frame, 95 if name == "full" else 85))
            (dirpath / "thumb.jpg").write_bytes(
                encode_jpeg_rgb(cv2.resize(full, (400, 225), interpolation=cv2.INTER_AREA), 85)
            )
            balls = q[23:].reshape(4, 7)
            px = mapper.project(balls[:, :3])
            st.top.enable_segmentation_rendering()
            seg = st.top.render()
            st.top.disable_segmentation_rendering()
            gaps = []
            for body in s.ids:
                geom_ids = np.flatnonzero(s.model.geom_bodyid == body)
                y, x = np.where((seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM) & np.isin(seg[:, :, 0], geom_ids))
                gap = int(min(x.min() - 160, 1119 - x.max(), y.min() - 180, 719 - y.max()))
                if gap < MARGIN:
                    raise RuntimeError(f"Ball {body} too close to crop on seed {seed}: {gap}px")
                gaps.append(gap)
            footprint = mapper.project(np.c_[q[:2] + mapper.foot, np.full(4, q[2])])
            assert inside(mapper.raw["box"], footprint)
            assert inside(mapper.raw["left"], px[:2]) and inside(mapper.raw["right"], px[2:])
            mj.mj_step(s.model, s.data, 200)
            mj.mj_forward(s.model, s.data)
            if s.data.warning.number.any() or any(s.inside()) or np.max(abs(s.data.xpos[s.ids] - balls[:, :3])) > 0.001:
                raise RuntimeError(f"Invalid settling for seed {seed}")
            rows.append(
                dict(
                    scene=seed + 1,
                    seed=seed,
                    box=q[:2].tolist(),
                    box_yaw=mapper.start["box_xy_yaw"][2],
                    footprint=footprint.tolist(),
                    balls=balls[:, :2].tolist(),
                    pixels=px.tolist(),
                    crop_centers=4,
                    crop_gaps_px=gaps,
                    qpos=q.tolist(),
                )
            )
            if (seed + 1) % 10 == 0:
                print(len(rows), "rendered", flush=True)
    finally:
        st.close()
    assert len({tuple(np.ravel(r["balls"])) for r in rows}) == 100
    (out / "scenes.json").write_text(json.dumps(dict(marks=marks, scenes=rows), indent=2))
    with (out / "coordinates.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            ["scene", "seed", "box_x_mm", "box_y_mm", "yaw_deg"]
            + [f"ball_{i}_{ax}_mm" for i in range(1, 5) for ax in "xy"]
            + ["centers_in_ora_crop", "min_ball_edge_clearance_px"]
        )
        for r in rows:
            w.writerow(
                [
                    r["scene"],
                    r["seed"],
                    *np.round(np.array(r["box"]) * 1000, 3),
                    round(np.degrees(r["box_yaw"]), 3),
                    *np.round(np.ravel(r["balls"]) * 1000, 3),
                    r["crop_centers"],
                    min(r["crop_gaps_px"]),
                ]
            )
    template = Path(__file__).with_suffix(".html").read_text()
    payload = (out / "scenes.json").read_text().replace("<", r"\u003c")
    (out / "index.html").write_text(template.replace("/*SCENE_DATA*/null", payload))
    with zipfile.ZipFile(out / "starts.zip", "w") as z:
        for path in [out / "scenes.json", out / "coordinates.csv", *sorted(out.glob("scene-*/*.jpg"))]:
            if path.name != "thumb.jpg":
                z.write(path, path.relative_to(out))
    print("All centers in crop:", sum(r["crop_centers"] == 4 for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/sponge-gallery/annotations/ep-1.json")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    render(args.source, args.out)
