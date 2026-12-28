"""Build the offline YAM marker uncapping and sorting station. SI units."""

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from scripts.real2sim.bottle_sim import BottleSim

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "ora_sim/ora_uncap_scene"
PROMPT = (
    "Uncap all three markers, one at a time, using both hands. Pull each black cap straight off. "
    "Put every cap in the red box on the right and every uncapped pen in the black box on the left. "
    "Release all six pieces inside their boxes. Keep the wrists apart and move one hand clear before reaching across."
)
PREFIXES = ("", "near_", "far_")
TABLE = 0.750
TRAYS = np.array([[0.655, -0.193, TABLE], [0.655, 0.193, TABLE]])
HALF = np.array([0.086, 0.052])
# Local z follows the marker toward its writing tip and cap.
QUAT = np.array([2**-0.5, -(2**-0.5), 0.0, 0.0])
WHITE = ".97 .96 .91 1"
DARK = ".04 .043 .048 1"


def vec(a):
    return " ".join(f"{v:.12g}" for v in a)


def pose(center, yaw):
    axis = np.array([-np.sin(yaw), np.cos(yaw), 0])
    q = np.empty(4)
    mj.mju_mulQuat(q, np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), QUAT)
    return np.r_[center - 0.0225 * axis, q, center + 0.0475 * axis, q]


def build(root=SCENE, fit=0.00012):
    source = ROOT / "ora_sim/ora_roll_scene"
    root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source / "assets", root / "assets", dirs_exist_ok=True)
    for f in ["lenses.json", "LICENSE", "NOTICE"]:
        shutil.copyfile(source / f, root / f)
    xml = ET.parse(source / "scene.xml")
    xml.getroot().set("model", "YAM uncap and sort")
    world = xml.find("worldbody")
    for name in ("roll", "marker"):
        world.remove(world.find(f"body[@name='{name}']"))

    def geom(b, kind, p, size, color, mass=0, **kw):
        if not mass:
            kw.update(contype="0", conaffinity="0")
        else:
            kw.update(solref=".003 1", solimp=".92 .98 .001", friction=".65 .001 .00025", condim="6")
        ET.SubElement(b, "geom", type=kind, pos=vec(p), size=vec(size), rgba=color, mass=str(mass), **kw)

    for name, xyz, color, accent in zip(
        ("red", "black"), TRAYS, (".52 .04 .033 1", ".04 .044 .055 1"), (".68 .06 .05 1", ".12 .13 .15 1")
    ):
        b = ET.SubElement(world, "body", name=name + "_tray", pos=vec(xyz))
        a, h = HALF
        geom(b, "box", [0, 0, 0.002], [a + 0.004, h + 0.004, 0.002], ".035 .036 .037 1", 0.07, name=name + "_floor")
        for sign in (-1, 1):
            for dim in [0, 1]:
                p = np.array([0.0, 0.0, 0.029])
                p[dim] = sign * (HALF[dim] + 0.002)
                size = [a, h + 0.004, 0.025]
                size[dim] = 0.002
                geom(b, "box", p, size, color, 0.02)
                p[2] = 0.054
                size[dim] = 0.0035
                size[2] = 0.001
                geom(b, "box", p, size, accent)
    initial = pose(np.array([0.622, -0.001, 0.7595]), np.pi + 0.19)

    def free(name, q):
        b = ET.SubElement(world, "body", name=name, pos=vec(q[:3]), quat=vec(q[3:]))
        ET.SubElement(b, "freejoint", name=name + "_joint")
        return b

    contacts = ET.SubElement(xml.getroot(), "contact")
    all_poses = []
    for prefix, initial in [
        ("", initial),
        ("far_", pose(np.array([0.745, -0.006, 0.7595]), np.pi - 0.065)),
        ("near_", pose(np.array([0.5165, 0.0036, 0.7595]), np.pi - 0.31)),
    ]:
        all_poses.extend(initial)
        pen = free(prefix + "marker", initial[:7])
        cap = free(prefix + "cap", initial[7:])

        def cyl(body, z0, z1, r, color, mass=0, **kw):
            geom(body, "cylinder", [0, 0, (z0 + z1) / 2], [r, (z1 - z0) / 2], color, mass, **kw)

        cyl(pen, -0.0475, 0.0475, 0.0085, WHITE, 0.011, name=prefix + "barrel")
        cyl(pen, -0.046, -0.043, 0.00857, ".67 .70 .73 1")
        cyl(pen, 0.042, 0.046, 0.00857, DARK)
        # Printed label faces the overhead camera.
        geom(pen, "box", [0, -0.00838, 0.004], [0.003, 0.00015, 0.028], ".74 .84 .87 1")
        geom(pen, "box", [0.002, -0.00855, 0.004], [0.00065, 0.00008, 0.028], ".13 .25 .35 1")
        for i, width in enumerate([0.018, 0.011, 0.008, 0.006, 0.01, 0.013]):
            geom(pen, "box", [0, -0.00856, -0.018 + i * 0.006], [width * 0.14, 0.00012, 0.0016], ".08 .17 .32 1")
        cyl(pen, 0.0475, 0.058, 0.0052, DARK, 0.0012, name=prefix + "neck")
        cyl(pen, 0.058, 0.063, 0.0035, ".18 .18 .17 1", 0.0005)
        cyl(pen, 0.063, 0.066, 0.002, DARK, 0.0003)
        # Convex segments form a hollow sleeve. The slightly undersized bore grips
        # the neck with compliant friction contacts. There is no scripted release.
        n = 12
        inner = 0.0052 - fit
        for i in range(n):
            t = 2 * np.pi * i / n
            r = (inner + 0.0088) / 2
            geom(
                cap,
                "box",
                [r * np.cos(t), r * np.sin(t), -0.0105],
                [(0.0088 - inner) / 2, 0.0088 * np.tan(np.pi / n), 0.0119],
                DARK,
                0.0024 / n,
                quat=vec([np.cos(t / 2), 0, 0, np.sin(t / 2)]),
                name=prefix + f"sleeve_{i}",
            )
        cyl(cap, 0.0014, 0.0225, 0.009, DARK, 0.0016, name=prefix + "cap_end")
        cyl(cap, 0.017, 0.018, 0.0091, ".18 .19 .2 1")
        for i in range(n):
            ET.SubElement(
                contacts,
                "pair",
                geom1=prefix + "neck",
                geom2=prefix + f"sleeve_{i}",
                condim="3",
                friction=".32 .32 .001 .0001 .0001",
                solref=".003 1",
                solimp=".25 .5 .001",
            )
    key = xml.find("keyframe/key")
    key.set("qpos", vec([*map(float, key.get("qpos").split()[:16]), *all_poses]))
    ET.indent(xml)
    xml.write(root / "scene.xml")


class UncapSim(BottleSim):
    def __init__(self, root=SCENE):
        super().__init__(root)

    def spawn(self, seed):
        rng = np.random.default_rng(seed)
        if seed:
            occupied = []
            for prefix in PREFIXES:
                pen = self.data.joint(prefix + "marker_joint")
                cap = self.data.joint(prefix + "cap_joint")
                base = self.model.qpos0
                idx = self.model.joint(prefix + "marker_joint").qposadr[0]
                rot = np.empty(9)
                mj.mju_quat2Mat(rot, base[idx + 3 : idx + 7])
                origin = base[idx : idx + 3] + 0.0225 * rot.reshape(3, 3)[:, 2]
                for _ in range(100):
                    center = origin.copy()
                    center[:2] += rng.uniform([-0.016, -0.019], [0.016, 0.019])
                    angle = rng.choice([0.0, np.pi]) + np.deg2rad(rng.uniform(-32, 32))
                    # Separate the projected marker spans with at least 6 mm of free space.
                    radius = 0.07 * abs(np.sin(angle)) + 0.0092
                    if all(abs(center[0] - x) > radius + r + 0.006 for x, r in occupied):
                        occupied.append((center[0], radius))
                        break
                else:
                    raise RuntimeError("No clear marker layout")
                target = pose(center, angle)
                pen.qpos[:] = target[:7]
                cap.qpos[:] = target[7:]
        mj.mj_forward(self.model, self.data)

    def removal(self, prefix=""):
        pen, cap = self.data.body(prefix + "marker"), self.data.body(prefix + "cap")
        axis = pen.xmat.reshape(3, 3)[:, 2]
        mouth = cap.xpos - 0.0225 * cap.xmat.reshape(3, 3)[:, 2]
        tip = pen.xpos + 0.066 * axis
        # Tip clear of the mouth and outside the sleeve even if the parts rotate.
        local = (tip - cap.xpos) @ cap.xmat.reshape(3, 3)
        out = abs(local[2]) > 0.0245 or np.linalg.norm(local[:2]) > 0.012
        gap = float((mouth - pen.xpos) @ axis - 0.0475)
        return gap, bool(out and np.linalg.norm(cap.xpos - pen.xpos) > 0.092)

    def inside(self):
        m, d = self.model, self.data
        # Trace columns alternate cap and pen for middle, near and far.
        touch = m.geom_bodyid[d.contact.geom]
        result = np.zeros((3, 2), bool)
        for j, (name, color, limits, r) in enumerate(
            [
                ("cap", "red", (-0.0225, 0.0225), 0.0092),
                ("marker", "black", (-0.0475, 0.066), 0.0085),
            ]
        ):
            tray = d.body(color + "_tray")
            floor = m.geom(color + "_floor").id
            supported = set(touch[np.any(d.contact.geom == floor, axis=1)].flat)
            valid = {}
            for i, prefix in enumerate(PREFIXES):
                obj = d.body(prefix + name)
                axis = obj.xmat.reshape(3, 3)[:, 2]
                ends = obj.xpos - tray.xpos + np.outer(limits, axis)
                extents = np.max(np.abs(ends), axis=0) + r * np.sqrt(np.maximum(0, 1 - axis**2))
                contacts = set(touch[np.any(touch == obj.id, axis=1)].flat)
                held = any(m.body(idx).name.startswith(("left_", "right_")) for idx in contacts)
                if not held and np.all(extents[:2] < HALF + 0.001) and extents[2] < 0.056 and ends[:, 2].min() > 0:
                    valid[obj.id] = (i, contacts)
            # A stacked piece may rest on another correctly contained piece.
            supported.discard(tray.id)
            for _ in PREFIXES:
                for idx, (i, contacts) in valid.items():
                    if idx in supported or contacts.intersection(supported & valid.keys()):
                        supported.add(idx)
                        result[i, j] = True
        return result.flatten().tolist()


if __name__ == "__main__":
    build()
