"""SpongeRL scene from the calibrated bottle rig. All lengths in metres."""

import copy
import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.real2sim.bottle_sim import BottleSim

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "ora_sim/ora_sponge_scene"
R = 0.0345
MASS = 0.016
TABLE = 0.75
NAMES = tuple(f"ball_{i + 1}" for i in range(4))


def vec(x):
    return " ".join(f"{v:.10g}" for v in x)


def quat(rot):
    return np.roll(rot.as_quat(), 1)


def decor(parent, color, **attrs):
    return ET.SubElement(parent, "geom", rgba=color, mass="0", contype="0", conaffinity="0", group="2", **attrs)


def smile(body):
    # The print follows the surface, rotates with the ball and has no collision or mass.
    ink = ".20 .095 .033 1"

    def surface(x, y):
        return np.array([x, y, (R**2 - x * x - y * y) ** 0.5])

    for x in (-0.0105, 0.0105):
        p = surface(x, 0.008)
        decor(body, ink, type="ellipsoid", pos=vec(0.987 * p), zaxis=vec(p), size=".0048 .006 .0012")
    curve = [surface(x, -0.014 + 23 * x * x) for x in np.linspace(-0.019, 0.019, 17)]
    for a, b in zip(curve, curve[1:]):
        decor(body, ink, type="capsule", fromto=vec(0.991 * np.r_[a, b]), size=".0012")
    for p in (curve[0], curve[-1]):
        decor(body, ink, type="sphere", pos=vec(0.984 * p), size=".002")


def poses(layout, rng=None):
    x, y, yaw = layout["box_xy_yaw"]
    box = np.r_[x, y, TABLE + 0.0001, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    home = np.array(layout["home"])
    home[[6, 13]] = (1 - home[[6, 13]]) * 0.04695
    arms = np.insert(home, [7, 14], home[[6, 13]])
    angles = layout["faces_deg"]
    balls = []
    for xy, angle in zip(layout["balls_xy"], angles, strict=True):
        rot = Rotation.from_euler("xyz", angle, degrees=True) if rng is None else Rotation.random(random_state=rng)
        balls.extend([*xy, TABLE + R + 0.0001, *quat(rot)])
    return np.r_[box, arms, balls], home


def build():
    from scripts.real2sim.sponge_fingers import add_fingers

    src = ROOT / "ora_sim/ora_eval_scene"
    shutil.copytree(src / "assets", SCENE / "assets", dirs_exist_ok=True)
    shutil.copyfile(src / "lenses.json", SCENE / "lenses.json")
    tree = ET.parse(src / "scene.xml")
    tree.getroot().set("model", "SpongeRL")
    world, assets = tree.find("worldbody"), tree.find("asset")
    for i in (1, 2):
        world.remove(world.find(f"body[@name='bottle_{i}']"))
    for mesh in assets.findall("mesh"):
        if mesh.get("name", "").startswith("profile_"):
            assets.remove(mesh)
    add_fingers(world, assets, SCENE / "assets")
    fit = json.loads((SCENE / "fit.json").read_text())
    for camera in ("left", "right"):
        # The source MJCF nests the right mount under the left mount.
        base = world.find(f".//body[@name='{camera}_base']")
        delta = np.array(fit[camera]["base_delta"])
        if camera == "right":
            delta -= fit["left"]["base_delta"]
        base.set("pos", vec(np.fromstring(base.get("pos"), sep=" ") + delta))
        for i, offset in enumerate(fit[camera]["joint_offsets"], 1):
            world.find(f".//joint[@name='{camera}_joint{i}']").set("ref", str(-offset))
        node = world.find(f".//camera[@name='{camera}']")
        if camera == "right":
            # Small yaw correction fitted in D405 camera space for the home views.
            mount = Rotation.from_quat(np.roll(np.fromstring(node.get("quat"), sep=" "), -1))
            node.set("quat", vec(quat(mount * Rotation.from_euler("y", -3.6, degrees=True))))
        node.set("resolution", "1280 720")
        node.set("sensorsize", "6.4 3.6")
        for attr in ("focalpixel", "principalpixel"):
            node.set(attr, vec(2 * np.fromstring(node.get(attr), sep=" ")))
    box = world.find("body[@name='bin_container']")
    for geom in box.findall("geom"):
        geom.set("rgba", ".72 .539 .33 1")
    for side in (-1, 1):
        decor(box, ".57 .405 .254 1", type="box", pos=vec([side * 0.091, 0, 0.00365]), size=".0318 .085 .00015")
        decor(box, ".38 .255 .14 1", type="box", pos=vec([side * 0.059, 0, 0.0036]), size=".0007 .085 .00011")
    ET.SubElement(assets, "material", name="foam", rgba="1 .806 .055 1", specular=".55", shininess=".32")
    world.find("body[@name='play_table']/geom").set("rgba", ".75 .745 .716 1")
    world.find("geom[@name='back_wall']").set("pos", ".935 0 1")
    tree.find("visual/headlight").set("ambient", ".49 .484 .48")
    tree.find("visual/quality").set("shadowsize", "2048")
    ET.SubElement(tree.find("visual"), "map", shadowclip=".29")
    light = world.find("light")
    light.set("dir", ".45 .28 -1")
    light.set("diffuse", ".374 .371 .368")
    ET.SubElement(world, "camera", name="review", pos=".29 0 1.28", xyaxes="0 -1 0 .80 0 .60", fovy="44")
    q, ctrl = poses(json.loads((SCENE / "starts.json").read_text())[0])
    box.set("pos", vec(q[:3]))
    box.set("quat", vec(q[3:7]))
    for i, name in enumerate(NAMES):
        pose = q[23 + 7 * i : 30 + 7 * i]
        body = ET.SubElement(world, "body", name=name, pos=vec(pose[:3]), quat=vec(pose[3:]))
        ET.SubElement(body, "freejoint", name=name + "_joint")
        ET.SubElement(
            body,
            "geom",
            type="sphere",
            size=str(R),
            name=name,
            material="foam",
            mass=str(MASS),
            priority="3",
            condim="6",
            friction="1.85 .004 .0009",
            solref=".005 1",
            solimp=".76 .95 .004",
        )
        smile(body)
    key = tree.find("keyframe/key")
    key.set("qpos", vec(q))
    key.set("ctrl", vec(ctrl))
    ET.indent(tree)
    tree.write(SCENE / "scene.xml")


class SpongeSim(BottleSim):
    names = NAMES

    def __init__(self, root=SCENE):
        self.starts = json.loads((root / "starts.json").read_text())
        super().__init__(root)
        self.ids = [self.model.body(n).id for n in self.names]
        self.robot = {i for i in range(self.model.nbody) if self.model.body(i).name.startswith(("left_", "right_"))}

    def reset(self, seed=None):
        if seed is None:
            super().reset()
        else:
            self.spawn(seed)

    def spawn(self, seed):
        if file := os.environ.get("ORA_SPONGE_STARTS"):
            # Alternate the two visibility groups, preserving one scene per GRPO group.
            scenes = json.loads(Path(file).read_text())["scenes"]
            index = (seed // 2) % 50 + (seed % 2) * 50
            row = scenes[index]
            if len(scenes) != 100 or row["group"] != ("original" if seed % 2 else "full"):
                raise ValueError("Expected 50 full and 50 original starts")
            m, d = self.model, self.data
            mj.mj_resetData(m, d)
            q = np.asarray(row["qpos"])
            d.mocap_pos[0], d.mocap_quat[0] = q[:3], q[3:7]
            d.qpos[:] = q[7:]
            d.ctrl[:] = poses(self.starts[0])[1]
            for side in ("left", "right"):
                m.actuator_biasprm[m.actuator(side + "_joint4").id, 2] = -1.0
            mj.mj_forward(m, d)
            if set(self.ids).intersection(m.geom_bodyid[d.contact.geom].flat) or any(self.inside()):
                raise ValueError(f"Invalid saved scene {index+1}")
            self.layout_seed = row["seed"]
            return
        # 0–4 reproduce the five real starts. Higher seeds jitter a measured arrangement.
        layout = self.starts[seed % len(self.starts)]
        rng = np.random.default_rng(seed) if seed >= len(self.starts) else None
        m, d = self.model, self.data
        for _ in range(300):
            q, ctrl = poses(layout, rng)
            if rng is not None:
                xyz = q[23:].reshape(4, 7)
                xyz[:, :2] += rng.uniform(-0.032, 0.032, (4, 2))
                if np.any(xyz[:, 0] > 0.802):
                    continue
            mj.mj_resetData(m, d)
            if m.body("bin_container").mocapid[0] >= 0:
                d.mocap_pos[0], d.mocap_quat[0] = q[:3], q[3:7]
                d.qpos[:] = q[7:]
            else:
                d.qpos[:] = q
            d.ctrl[:] = ctrl
            mj.mj_forward(m, d)
            if not set(self.ids).intersection(m.geom_bodyid[d.contact.geom].flat):
                self.layout_seed = seed
                return
            if rng is None:
                break
        raise ValueError(f"Ball collision at reset for seed {seed}")

    def inside(self):
        d, m = self.data, self.model
        box = d.body("bin_container")
        rot = box.xmat.reshape(3, 3)
        local = (d.xpos[self.ids] - box.xpos) @ rot
        # Entire sphere beneath rim, inside side walls, with 1 mm wall and 2 mm floor contact tolerance.
        contained = (np.abs(local[:, :2]) + R <= [0.124, 0.0875]).all(axis=1)
        contained &= (local[:, 2] >= R + 0.0035 - 0.002) & (local[:, 2] + R <= 0.13)
        contained &= rot[2, 2] > 0.95
        contacts = m.geom_bodyid[d.contact.geom]
        for i, body in enumerate(self.ids):
            if contained[i] and self.robot.intersection(contacts[(contacts == body).any(axis=1)].flat):
                contained[i] = False
        return contained.tolist()


class AnchoredSpongeSim(SpongeSim):
    """Fixed per-reset box with full collision geometry and no free joint."""

    @classmethod
    def load_model(cls, root):
        tree = ET.parse(root / "scene.xml")
        tree.find("compiler").set("meshdir", str((root / "assets").resolve()))
        box = tree.find("worldbody/body[@name='bin_container']")
        key = tree.find("keyframe/key")
        if not getattr(cls, "free_box", False):
            box.remove(box.find("freejoint"))
            box.set("mocap", "true")
            key.set("qpos", " ".join(key.get("qpos").split()[7:]))
        for i, name in enumerate(cls.names[len(NAMES):]):
            # Copy the calibrated sphere and all non-colliding print geoms.
            body = copy.deepcopy(tree.find("worldbody/body[@name='ball_1']"))
            body.set("name", name)
            body.find("freejoint").set("name", name + "_joint")
            body.find("geom").set("name", name)
            xyz = vec([0.6, (-1)**i * 0.45, TABLE + R + 0.0001])
            body.set("pos", xyz)
            tree.find("worldbody").append(body)
            key.set("qpos", key.get("qpos") + " " + xyz + " 1 0 0 0")
        return mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))

    def trace_pose(self):
        if not self.model.nmocap:
            return self.data.qpos.copy()
        # Preserve the free-box pose layout for the existing replay renderer.
        return np.r_[self.data.mocap_pos[0], self.data.mocap_quat[0], self.data.qpos]


if __name__ == "__main__":
    build()
