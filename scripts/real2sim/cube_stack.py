"""Build and run the letter-cube environment in the calibrated YAM scene."""

import json
import shutil
import string
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from scripts.real2sim.bottle_sim import BottleSim

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "ora_sim/ora_cube_scene"
TABLE = 0.75
DEFAULT = dict(
    edge_mm=30,
    mass_g=16,
    blocks=[
        dict(letter="T", color="blue", xy=[0.65451, 0.14578], yaw_deg=2),
        dict(letter="F", color="green", xy=[0.65168, -0.01814], yaw_deg=0),
        dict(letter="A", color="red", xy=[0.63227, -0.19565], yaw_deg=-4),
    ],
)
COLORS = {"blue": (155, 90, 41), "green": (49, 145, 115), "red": (40, 49, 171)}


def vec(a):
    return " ".join(f"{v:.10g}" for v in a)


def pose(xy, angle, edge):
    return np.r_[xy, TABLE + edge * 0.5 + 0.0003, np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)]


def label(letter, color):
    ink = COLORS[color]
    canvas = np.full((192, 192, 3), (175, 219, 239), np.uint8)
    cv2.rectangle(canvas, (10, 10), (181, 181), ink, 19, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_TRIPLEX
    scale = 4.3 if letter not in "MW" else 3.6
    (w, h), _ = cv2.getTextSize(letter, font, scale, 5)
    cv2.putText(canvas, letter, ((192 - w) // 2, (192 + h) // 2), font, scale, ink, 5, cv2.LINE_AA)
    side = np.full_like(canvas, (152, 191, 215))
    cv2.rectangle(side, (12, 12), (179, 179), (130, 166, 193), 3, cv2.LINE_AA)
    cv2.circle(side, (96, 96), 38, ink, 6, cv2.LINE_AA)
    return np.vstack([side] * 4 + [cv2.rotate(canvas, cv2.ROTATE_90_CLOCKWISE), side])


def build(config=DEFAULT, root=SCENE):
    src = ROOT / "ora_sim/ora_roll_scene"
    root.mkdir(exist_ok=True, parents=True)
    shutil.copytree(src / "assets", root / "assets", dirs_exist_ok=True)
    for f in ("LICENSE", "NOTICE", "lenses.json"):
        shutil.copyfile(src / f, root / f)
    xml = ET.parse(src / "scene.xml")
    xml.getroot().set("model", "YAM alphabetical cubes")
    world = xml.find("worldbody")
    asset = xml.find("asset")
    ET.SubElement(world, "camera", name="tower", pos=".245 0 .925", xyaxes="0 -1 0 .427 0 .904", fovy="30")
    for name in ("roll", "marker"):
        world.remove(world.find(f"body[@name='{name}']"))
    for color in COLORS:
        for letter in string.ascii_uppercase:
            filename = f"{color}_{letter}.png"
            assert cv2.imwrite(str(root / "assets" / filename), label(letter, color))
            ET.SubElement(
                asset,
                "texture",
                name=color + letter,
                file="assets/" + filename,
                type="cube",
                gridsize="6 1",
                gridlayout="RLUDFB",
            )
            ET.SubElement(
                asset, "material", name=color + letter, texture=color + letter, specular=".05", shininess=".1"
            )
    blocks = config["blocks"]
    if len(blocks) != 3 or len(set(b["letter"] for b in blocks)) != 3:
        raise ValueError("Three distinct uppercase letters required")
    edge = config["edge_mm"] * 0.001
    key = xml.find("keyframe/key")
    q = list(map(float, key.get("qpos").split()[:16]))
    for i, b in enumerate(blocks):
        name = "cube_" + str(i)
        p = pose(b["xy"], np.deg2rad(b["yaw_deg"]), edge)
        body = ET.SubElement(world, "body", name=name, pos=vec(p[:3]), quat=vec(p[3:]))
        ET.SubElement(body, "freejoint", name=name)
        ET.SubElement(
            body,
            "geom",
            type="box",
            name=name,
            material=b["color"] + b["letter"],
            size=vec([edge / 2] * 3),
            mass=str(config["mass_g"] * 0.001),
            condim="4",
            friction=".8 .002 .0001",
            solref=".004 1",
            solimp=".93 .98 .001",
        )
        q.extend(p)
    key.set("qpos", vec(q))
    ET.indent(xml)
    xml.write(root / "scene.xml")
    (root / "layout.json").write_text(json.dumps(config, indent=2))


class CubeSim(BottleSim):
    def __init__(self, root=SCENE):
        self.config = json.loads((root / "layout.json").read_text())
        self.edge = self.config["edge_mm"] * 0.001
        super().__init__(root)
        self.spawn(0)

    def spawn(self, seed):
        rng = np.random.default_rng(seed)
        blocks = self.config["blocks"]
        letters = [b["letter"] for b in blocks]
        if seed:
            letters = list(rng.choice(list(string.ascii_uppercase), 3, replace=False))
        names = [f"cube_{i}" for i in range(3)]
        self.names = [names[i] for i in np.argsort(letters)]
        self.letters = sorted(map(str, letters))
        for i, name in enumerate(names):
            self.model.geom(name).matid[0] = self.model.material(blocks[i]["color"] + letters[i]).id
            xy = np.array(blocks[i]["xy"], float)
            yaw = blocks[i]["yaw_deg"]
            if seed:
                xy += rng.uniform(-0.025, 0.025, 2)
                yaw += rng.uniform(-12, 12)
            self.data.joint(name).qpos[:] = pose(xy, np.deg2rad(yaw), self.edge)
        mj.mj_forward(self.model, self.data)

    def inside(self):
        m, d = self.model, self.data
        ids = [m.geom(n).id for n in self.names]
        contacts = {tuple(sorted(c.geom)) for c in d.contact if c.dist <= 0.0003}

        def touching(a, b):
            return tuple(sorted((a, b))) in contacts

        def free(i):
            return not any(
                m.body(m.geom_bodyid[g]).name.startswith(("left_", "right_"))
                for pair in contacts
                if ids[i] in pair
                for g in pair
            )

        def on(i):
            low, up = [d.body(n) for n in self.names[i - 1 : i + 1]]
            offset = up.xpos - low.xpos
            return bool(
                touching(ids[i - 1], ids[i])
                and free(i)
                and abs(offset[2] - self.edge) < self.edge * 0.10
                and np.linalg.norm(offset[:2]) < self.edge * 0.24
                and all(obj.xmat[8] > 0.97 for obj in (low, up))
            )

        pair = touching(ids[0], m.geom("table_plane").id) and free(0) and on(1)
        return [pair, pair and on(2)]


if __name__ == "__main__":
    build()
