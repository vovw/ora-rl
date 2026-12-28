"""Jointly fit D435 and D405 mounting corrections from recorded Home views."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
import json
import shutil
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/real2sim"
RUN = "bottles-20261219-013619-059653-demo"
FRAMES = BASE / "starts" / RUN
OUT = ROOT / "outputs/home-fit/episode1"
CAL = json.loads((BASE / "calibration/intrinsics.json").read_text())
NAMES = ["top", "left", "right"]
Q = np.load(FRAMES / "q.npy")
# Manually digitized box corners from trial_frames. Top pixel coordinates relative
# to full D435 crop (480,50); far L/R then near L/R, then near bottom L/R.
TOP = np.array(
    [
        [146, 26, 326, 16, 159, 268, 356, 256, 163, 313, 340, 304],
        [122, 71, 306, 68, 119, 322, 321, 320, 128, 362, 308, 360],
        [130, 79, 314, 78, 122, 333, 325, 333, 130, 371, 312, 373],
        [57, 102, 242, 106, 36, 359, 238, 365, 54, 394, 235, 399],
        [99, 68, 283, 65, 95, 319, 296, 316, 107, 359, 283, 356],
        [107, 71, 290, 74, 90, 323, 292, 328, 102, 362, 282, 367],
        [117, 53, 298, 55, 104, 300, 302, 304, 113, 342, 291, 346],
        [136, 65, 318, 58, 140, 314, 340, 308, 145, 355, 323, 351],
        [140, 84, 325, 87, 126, 338, 328, 343, 134, 376, 316, 381],
        [140, 40, 401, 39, 134, 198, 416, 202, 143, 257, 390, 262],
    ]
).reshape(-1, 6, 2) + [480, 50]
# D405 model pixels, near L/R then bottom L/R. NaNs mark occluded corners.
X = np.nan
WRIST = np.array(
    [
        [[447, 80, 608, 22, 408, 144, X, X], [132, 62, 301, 104, 186, 128, 315, 167]],
        [[405, 149, 567, 87, 374, 195, X, X], [113, 89, 263, 153, 173, 149, 291, 201]],
        [[421, 141, 596, 78, 383, 187, X, X], [119, 118, 265, 188, 174, 172, 291, 230]],
        [[343, 211, 533, 144, 329, 242, X, X], [34, 88, 166, 158, 119, 131, 221, 205]],
        [[384, 151, 550, 91, 360, 197, X, X], [94, 81, 243, 140, 155, 134, 274, 192]],
        [[379, 156, 550, 102, 356, 202, X, X], [96, 89, 232, 148, 154, 146, 266, 198]],
        [[377, 133, 543, 79, 357, 182, X, X], [108, 66, 253, 131, 163, 131, 281, 186]],
        [[421, 134, 577, 74, 387, 183, X, X], [131, 89, X, X, 182, 151, X, X]],
        [[426, 161, 595, 103, 391, 202, X, X], [111, 97, 260, 173, 166, 156, 288, 216]],
        [[354, 35, X, X, 338, 112, X, X], [182, 11, 414, 90, 219, 88, 390, 155]],
    ]
).reshape(-1, 2, 4, 2)


def lens(name):
    spec = CAL[name]["raw_rgb" if name == "top" else "ora_rgb"]
    return np.array([[spec["fx"], 0, spec["cx"]], [0, spec["fy"], spec["cy"]], [0, 0, 1.0]]), np.array(
        CAL[name]["coefficients"]
    )


LENSES = [lens(n) for n in NAMES]


def boxes(params):
    p = params.reshape(-1, 3)
    half = np.tile([0.1265, 0.09], (len(p), 1))
    if len(p) == 10:
        half[-1] = half[-1, ::-1]
    xy = half[:, None, :] * np.array([[1, 1], [1, -1], [-1, 1], [-1, -1], [-1, 1], [-1, -1]])
    xy = xy @ Rotation.from_euler("z", p[:, 2:3]).as_matrix()[:, :2, :2].transpose(0, 2, 1) + p[:, None, :2]
    return np.dstack((xy, np.tile([0.88] * 4 + [0.75] * 2, (len(p), 1))))


def project(xyz, t, r, k):
    a = (xyz - t[..., None, :]) @ r
    K, D = LENSES[k]
    return cv2.projectPoints(a.reshape(-1, 3), np.zeros(3), np.zeros(3), K, D)[0].reshape(a.shape[:-1] + (2,))


def correct(p, t, r):
    return t + p[:3] @ r.T if r.ndim == 2 else t + (r @ p[:3]), r @ Rotation.from_rotvec(p[3:]).as_matrix()


def setup():
    m = mj.MjModel.from_xml_path(str(ROOT / "outputs/home-fit/scene.xml"))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    poses = [[] for _ in NAMES]
    for q in Q:
        for side, a in zip(NAMES[1:], q.reshape(2, 7), strict=True):
            for k, val in enumerate(a[:6], 1):
                d.joint(f"{side}_joint{k}").qpos[0] = val
        mj.mj_forward(m, d)
        for i, name in enumerate(NAMES):
            c = d.cam(name)
            poses[i].append((c.xpos.copy(), c.xmat.reshape(3, 3) @ np.diag([1, -1, -1])))
    return [(np.array(t), np.array(r)) for t, r in (zip(*pose) for pose in poses)]


POSES = setup()


def unproject(pixel, k, depth):
    K = LENSES[k][0]
    return (np.c_[pixel, np.ones(len(pixel))] @ np.linalg.inv(K).T) * np.array(depth)[:, None]


# Pixel pairs from the original nominal I2RT depth render and recorded D435.
def arm_features():
    old = np.array([[430, 416], [956, 396], [395, 530], [988, 508], [303, 337], [1124, 300]])
    depth = [0.632, 0.608, 0.594, 0.570, 0.539, 0.513]
    t, r = POSES[0]
    xyz = unproject(old, 0, depth) @ r[0].T + t[0]
    uv = np.array([[464, 437], [939, 435], [431, 554], [981, 544], [348, 354], [1102, 333]])
    return xyz, uv


def fit():
    xyz, uv = arm_features()
    f = np.array([[145, 280], [495, 280]])
    tips = [unproject(f, i, [0.088, 0.088]) for i in [1, 2]]
    seen = [[[154, 271], [485, 268]], [[159, 271], [501, 267]]]

    def residual(x, report=False):
        p = x[:18].reshape(3, 6)
        world = boxes(x[19:])
        t, r = correct(p[0], *POSES[0])
        a = project(world, t, r, 0) - TOP
        offset = x[18] * np.array([0, 1, 0])
        b = project(xyz + np.tile([offset, -offset], (3, 1)), t[0], r[0], 0) - uv
        tape = project(np.array([[0.2525, y, 0.783] for y in [0.1, 0, -0.1]]), t[0], r[0], 0) - [
            [584, 692],
            [700, 694],
            [814, 695],
        ]
        err = [
            np.array([x[18] / 0.014]),
            tape.ravel() / 8,
            a[:7].ravel() / 2.5,
            b.ravel() / 5,
            p[0] / [0.045, 0.045, 0.05, 0.06, 0.06, 0.06],
        ]
        for j in [1, 2]:
            t, r = correct(p[j], *POSES[j])
            e = project(world[:, 2:], t + offset * (3 - 2 * j), r, j) - WRIST[:, j - 1]
            train = e[:7]
            gt = project(tips[j - 1], p[j, :3], Rotation.from_rotvec(p[j, 3:]).as_matrix(), j) - seen[j - 1]
            err.extend(
                [train[np.isfinite(train)] / 4, gt.ravel() / 4, p[j] / [0.005] * np.array([1, 1, 1, 0.07, 0.07, 0.07])]
            )
            if report:
                print(
                    j,
                    "tips",
                    gt.round(1),
                    "error",
                    np.nanmean(np.linalg.norm(e, axis=2), axis=1).round(1),
                    "held",
                    np.nanmean(np.linalg.norm(e[7:], axis=2)),
                )
        if report:
            print(
                "span",
                0.610 + 2 * x[18],
                "tape",
                tape.round(2),
                "cams",
                p,
                "arm residual",
                b.round(1),
                "box residual",
                a[0].round(1),
                "layouts",
                x[19:].reshape(-1, 3),
            )
        return np.concatenate(err)

    x = least_squares(
        residual, np.r_[np.zeros(19), np.tile([0.65, 0, 0], 10)], loss="soft_l1", f_scale=2, max_nfev=90
    ).x
    # Freeze camera parameters before localizing the held-out box from overhead only.
    t, r = correct(x[:6], *POSES[0])

    def test_layout(z):
        predicted = project(boxes(np.r_[x[19:40], z]), t, r, 0)
        return (predicted[7:] - TOP[7:]).ravel()

    x[40:] = least_squares(test_layout, np.tile([0.65, 0, 0], 3)).x
    residual(x, True)
    return x


def locate_bottles(x):
    t, r = correct(x[:6], *POSES[0])
    result = []
    for height, radius, cap, base in [(0.285, 0.040, [533, 94], [568, 291]), (0.260, 0.035, [1022, 93], [935, 278])]:

        def residual(xy):
            ring = np.arange(120) * np.pi / 60
            points = np.vstack(
                [
                    [*xy, 0.7505 + height],
                    np.c_[xy[0] + radius * np.cos(ring), xy[1] + radius * np.sin(ring), np.full(120, 0.7505)],
                ]
            )
            projected = project(points, t[0], r[0], 0)
            low = projected[projected[:, 1].argmax()]
            return np.r_[projected[0] - cap, (low - base) * [0.35, 0.8]]

        xy = least_squares(residual, [0.7, 0.0]).x
        print("Bottle", xy, residual(xy))
        result.append(xy)
    return result


def build_scene(x):
    from fit_home import make, vec

    config = json.loads(Path(__file__).with_name("home_fit.json").read_text())
    config["arm_spacing_mm"] = 610 + 2000 * x[18]
    center = np.array([0.445, 0])
    config["table"]["center_xy_mm"] = (1000 * center).tolist()
    config["box"].update(xy_mm=(x[19:21] - center) * 1000, yaw_deg=np.rad2deg(x[21]), color="#c39359")
    for b, xy in zip(config["upright"], locate_bottles(x), strict=True):
        b["xy_mm"] = (xy - center) * 1000
    config["upright"][0].update(color="#733039", cap="#691f2b")
    config["upright"][1].update(color="#b0400d", cap="#f7eee9")
    t, r = correct(x[:6], *POSES[0])
    top = config["cameras"]["top"]
    top.update(CAL["top"]["raw_rgb"], xyz_m=t[0], xyaxes=np.r_[r[0, :, 0], -r[0, :, 1]])
    for name in NAMES[1:]:
        config["cameras"][name].update(CAL[name]["ora_rgb"])
    scene = make(config, Q[0])
    root = scene.getroot()
    world = root.find("worldbody")
    for j, name in enumerate(NAMES[1:], 1):
        cam = world.find(f".//camera[@name='{name}']")
        p = x[6 * j : 6 * j + 6]
        quat = Rotation.from_matrix(Rotation.from_rotvec(p[3:]).as_matrix() @ np.diag([1, -1, -1])).as_quat()
        cam.attrib.update(pos=vec(p[:3]), quat=vec(quat[[3, 0, 1, 2]]))
        world.find(f".//body[@name='{name}_camera']/geom").set("rgba", ".11 .115 .12 1")
        housing = world.find(f".//body[@name='{name}_camera']")
        import xml.etree.ElementTree as ET

        def detail(parent, kind, pos, size, rgba, **kw):
            ET.SubElement(
                parent, "geom", type=kind, pos=pos, size=size, rgba=rgba, contype="0", conaffinity="0", mass="0", **kw
            )

        detail(housing, "box", ".001 0 -.010", ".0265 .0212 .0102", ".62 .65 .68 1")
        detail(housing, "sphere", "-.013 -.021 -.012", ".004", ".04 .37 .23 1")
        # Short visible cable from the D405 bracket on the recorded pose.
        points = np.array([[-0.025, -0.002, -0.024], [-0.05, 0.01, -0.06], [-0.06, 0.12, -0.095], [-0.04, 0.18, -0.22]])
        if j == 1:
            points[:, 0] *= -1
        u = np.linspace(0, 1, 19)[:, None]
        curve = np.hstack(((1 - u) ** 3, 3 * (1 - u) ** 2 * u, 3 * (1 - u) * u**2, u**3)) @ points
        for start, end in zip(curve, curve[1:]):
            ET.SubElement(
                housing,
                "geom",
                type="capsule",
                size=".0033",
                fromto=vec(np.r_[start, end]),
                mass="0",
                rgba=".08 .095 .125 1",
                contype="0",
                conaffinity="0",
            )
    detail(world, "box", ".921 0 .69", ".083 .8 .005", ".20 .135 .10 1")
    detail(world, "box", ".986 0 .84", ".007 .8 .011", ".76 .78 .8 1")
    detail(world, "ellipsoid", ".936 -.35 .76", ".026 .125 .16", ".065 .065 .075 1")
    detail(world, "box", ".935 .52 .785", ".022 .10 .011", ".08 .095 .115 1")
    detail(world.find("body[@name='bottle_2']"), "cylinder", "0 0 .2603", ".0249 .0003", ".42 .18 .08 1")
    detail(world.find("body[@name='bottle_2']"), "cylinder", "0 0 .2607", ".015 .0005", ".97 .96 .94 1")
    for geom in world.findall(".//geom[@type='mesh']"):
        if geom.get("mesh") in ("profile_1_0", "profile_1_1", "profile_2_0", "profile_2_1"):
            continue
        if geom.get("rgba") == ".115 .125 .135 1":
            geom.set("rgba", ".090 .099 .11 1")
    root.find("visual/headlight").attrib.update(ambient=".32 .315 .31", diffuse=".10 .10 .10", specular=".05 .05 .05")
    world.find("light").attrib.update(dir=".32 .04 -1", diffuse=".55 .53 .51", specular=".7 .68 .62")
    world.find("geom[@name='back_wall']").attrib.update(pos=".995 0 1", rgba=".63 .67 .72 1")
    world.find("geom[@name='back_wall_collision']").set("pos", ".995 0 1")
    for geom in world.findall("geom"):
        if geom.get("pos", "").startswith("0.839 "):
            geom.set("pos", "0.985 " + geom.get("pos").split(" ", 1)[1])
    scene.write(OUT / "scene.xml")
    # Record the test observations separately from the values used in optimization.
    errors = {}
    for k, name in enumerate(NAMES):
        t, r = correct(x[6 * k : 6 * k + 6], *POSES[k])
        if k:
            t = t + x[18] * np.array([0, 3 - 2 * k, 0])
        pred = project(boxes(x[19:])[:, 2 if k else 0 :], t, r, k)
        target = WRIST[:, k - 1] if k else TOP
        dist = np.linalg.norm(pred - target, axis=2)
        errors[name] = {
            "mean_corner_px_per_start": np.nanmean(dist, axis=1).tolist(),
            "visible_count": np.isfinite(dist).sum(axis=1).tolist(),
        }
        if k:
            errors[name]["held_out_mean_px"] = float(np.nanmean(dist[7:]))
    (OUT / "errors.json").write_text(json.dumps(errors, indent=2))
    shutil.copyfile(Path(__file__).with_name("episode.html"), OUT / "index.html")
    (OUT / "fit.json").write_text(
        json.dumps(
            dict(run=RUN, q=Q[0].tolist(), parameters=x.tolist(), config=config, calibration=CAL),
            default=lambda a: a.tolist(),
            indent=2,
        )
    )


def render():
    m = mj.MjModel.from_xml_path(str(OUT / "scene.xml"))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    mj.mj_forward(m, d)
    print("contacts", d.ncon)
    for k, name in enumerate(NAMES):
        w, h = m.cam_resolution[m.cam(name).id]
        with mj.Renderer(m, height=int(h), width=int(w)) as renderer:
            # Integrate a broad ceiling source for soft shadows, independent of the real images.
            n = int(os.getenv("SAMPLES", "256"))
            total = np.zeros((h, w, 3), np.float32)
            for a in range(n):
                angle = 2.39996323 * a
                radius = 0.315 * np.sqrt((a + 0.5) / n)
                d.light_xdir[0] = [0.21 + radius * np.cos(angle), 0.015 + radius * np.sin(angle), -1]
                d.light_xdir[0] /= np.linalg.norm(d.light_xdir[0])
                renderer.update_scene(d, camera=name)
                total += renderer.render()
            img = cv2.GaussianBlur(total / n, (5, 5), 0.68)
            img = np.clip(img * (0.69 if k else 0.95) + 3, 0, 255).astype(np.uint8)[:, :, ::-1]
        if k:
            K, D = LENSES[k]
            coords = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
            uv = cv2.undistortPoints(coords.reshape(-1, 1, 2), K, D, P=K).reshape(h, w, 2)
            img = cv2.remap(img, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            cv2.imwrite(str(OUT / "full.png"), img)
            img = img[180:, 160:1120]
        cv2.imwrite(str(OUT / f"{name}.png"), img)
    for name in [*NAMES, "full"]:
        shutil.copyfile(FRAMES / f"0-{name}.png", OUT / f"real-{name}.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    build_scene(fit())
    render()
