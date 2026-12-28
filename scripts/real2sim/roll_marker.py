"""Build the Episode 2 MuJoCo scene offline from the calibrated YAM rig."""

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from scripts.real2sim.bottle_sim import BottleSim, DEFAULT

SCENE = Path(__file__).resolve().parents[2] / "ora_sim/ora_roll_scene"
EP = Path.home() / "karma/demos/ora-icl-roll-marker-20261220-071647/demo-02"
TABLE = 0.750
R, BORE, H = 0.0425, 0.0225, 0.099
L, RAD, CAP_LENGTH = 0.140, 0.009, 0.045
PROMPT = (
    "Stand the toilet paper roll upright with the right gripper, hole facing up. "
    "Release it. Use the left gripper to put the marker into the hole and release it."
)


def vec(v):
    return " ".join(f"{x:.10g}" for x in v)


def build(root=SCENE):
    root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(DEFAULT / "assets", root / "assets", dirs_exist_ok=True)
    for f in ("LICENSE", "NOTICE"):
        shutil.copy(DEFAULT / f, root / f)
    lenses = json.loads((DEFAULT / "fit.json").read_text())["calibration"]
    for lens in lenses.values():
        lens.pop("serial", None)
    (root / "lenses.json").write_text(json.dumps(lenses, indent=2))
    xml = ET.parse(DEFAULT / "scene.xml")
    xml.getroot().set("model", "YAM roll and marker")
    world = xml.find("worldbody")
    for name in ("bin_container", "bottle_1", "bottle_2"):
        world.remove(world.find(f"body[@name='{name}']"))
    world.find("body[@name='play_table']/geom").set("rgba", ".76 .75 .73 1")
    xml.find("visual/quality").set("shadowsize", "2048")
    world.find("light").attrib.update(diffuse=".28 .27 .26", specular=".18 .18 .18")
    ET.SubElement(
        world,
        "light",
        pos=".4 .2 1.6",
        dir="-.2 .1 -1",
        directional="true",
        castshadow="false",
        diffuse=".20 .20 .21",
        specular="0 0 0",
    )
    # Let contact constrain finger travel under load. Use the same force-limited
    # servo and contact settings for the two hands in replay and policy rollouts.
    xml.find("option").set("impratio", "100")
    for actuator in xml.findall("actuator/position[@class='finger']"):
        actuator.attrib.update(kp="5000", kv=str(0.95 * np.sqrt(5000 * 0.7)), forcerange="-16 16")
    for constraint in xml.findall("equality/joint"):
        constraint.set("solref", ".002 1")
    for tip in world.iter("body"):
        if "_tip_" in tip.get("name", ""):
            tip.find("geom").attrib.update(
                condim="6", priority="2", friction="3 .01 .002", solref=".0025 1", solimp=".7 .95 .004"
            )
    # The trace uses 1=open. Each of the two slider coordinates is in metres.
    q = np.array(
        next(
            x["meas"] for x in map(json.loads, (EP / "chunk_trace.jsonl").read_text().splitlines()) if x["ev"] == "tick"
        )
    )
    q[[6, 13]] *= 0.04695
    state = np.insert(q, [7, 14], q[[6, 13]]).tolist()
    camera = BottleSim().data.cam("top")

    def project(u, v, z):
        ray = camera.xmat.reshape(3, 3) @ [(u - 427.156) / 604.127, (241.737 - v) / 603.536, -1]
        return camera.xpos + ray * ((z - camera.xpos[2]) / ray[2])

    def object_body(name, ends, radius, offset, yaw_deg):
        a, b = [project(*p, TABLE + radius + 0.0003) for p in ends]
        quat = np.empty(4)
        mj.mju_quatZ2Vec(quat, (b - a) / np.linalg.norm(b - a))
        yaw = np.deg2rad(yaw_deg) / 2
        mj.mju_mulQuat(quat, np.array([np.cos(yaw), 0, 0, np.sin(yaw)]), quat.copy())
        center = (a + b) / 2
        center[:2] += offset
        body = ET.SubElement(world, "body", name=name, pos=vec(center), quat=vec(quat))
        ET.SubElement(body, "freejoint", name=name + "_joint")
        state.extend([*center, *quat])
        return body

    # Small fixed registration offsets fitted to the wrist views and Episode 2 contacts.
    roll = object_body("roll", [(576, 210), (610, 274)], R, (0.006, -0.002), 0)
    marker = object_body("marker", [(331, 221), (337, 310)], RAD, (0.002, -0.014), -2)
    # A convex cylinder would seal the hole. Overlap tangential boxes only at seams.
    n = 32
    for i in range(n):
        angle = i * 2 * np.pi / n
        radial = np.array([np.cos(angle), np.sin(angle), 0])
        for r0, r1, color, mass in [
            (BORE, R, ".94 .88 .78 1", 0.064 / n),
            (BORE - 0.0001, BORE + 0.0001, ".13 .29 .21 1", 0),
        ]:
            kw = (
                dict(condim="6", priority="1", friction=".9 .002 .003", solref=".006 1")
                if mass
                else dict(contype="0", conaffinity="0")
            )
            ET.SubElement(
                roll,
                "geom",
                type="box",
                pos=vec((r0 + r1) / 2 * radial),
                euler=vec([0, 0, angle]),
                mass=str(mass),
                rgba=color,
                size=vec([(r1 - r0) / 2, r1 * np.tan(np.pi / n), H / 2]),
                **kw,
            )
    cap_start = L / 2 - CAP_LENGTH
    for lo, hi, r, c in [
        (-L / 2, -0.054, 0.008, ".94 .94 .93 1"),
        (-0.054, cap_start - 0.003, 0.008, ".12 .14 .17 1"),
        (cap_start - 0.003, cap_start, 0.008, ".85 .85 .85 1"),
        (cap_start, L / 2, RAD, ".055 .05 .06 1"),
    ]:
        ET.SubElement(
            marker,
            "geom",
            type="cylinder",
            size=vec([r, (hi - lo) / 2]),
            pos=vec([0, 0, (hi + lo) / 2]),
            rgba=c,
            mass=str(0.017 * (hi - lo) / L),
            condim="6",
            friction=".48 .001 .00025",
            priority="1",
            solref=".002 1",
            solimp=".995 .999 .001",
        )
    xml.find("keyframe/key").attrib.update(qpos=vec(state), ctrl=vec(q))
    ET.indent(xml)
    xml.write(root / "scene.xml")


class RollMarkerSim(BottleSim):
    def __init__(self, root=SCENE):
        super().__init__(root)

    def inside(self):
        """Released upright roll and deep insertion, independent of marker end."""
        d, m = self.data, self.model
        roll, pen = d.body("roll"), d.body("marker")
        basis = roll.xmat.reshape(3, 3)
        ids = {roll.id, pen.id}
        held = set()
        supported = set()
        table_id = m.geom("table_plane").id
        for c in d.contact:
            a, b = m.geom_bodyid[c.geom]
            if table_id in c.geom:
                supported.update((a, b))
            for x, y in ((a, b), (b, a)):
                if x in ids and y not in ids and y != 0:
                    held.add(x)
        upright = (
            abs(basis[2, 2]) > 0.985
            and abs(roll.xpos[2] - TABLE - H / 2) < 0.004
            and roll.id in supported
            and roll.id not in held
        )
        p = (pen.xpos - roll.xpos) @ basis
        axis = pen.xmat.reshape(3, 3)[:, 2] @ basis
        if basis[2, 2] < 0:
            p[2] *= -1
            axis[2] *= -1
        if axis[2] < 0:
            axis *= -1
        low, high = p - L / 2 * axis, p + L / 2 * axis
        rim = p[:2] + (H / 2 - p[2]) * axis[:2] / max(axis[2], 1e-6)
        inserted = (
            upright
            and pen.id in supported
            and pen.id not in held
            and high[2] > H / 2
            and -H / 2 - 0.003 < low[2] < -H / 2 + 0.006
            and max(np.linalg.norm(low[:2]), np.linalg.norm(rim)) < BORE - 0.006
        )
        return [bool(upright), bool(inserted)]


def check():
    sim = RollMarkerSim()
    m, d = sim.model, sim.data

    def settle(expected):
        for _ in range(15):
            mj.mj_step(m, d, nstep=100)
            mj.mj_forward(m, d)
            if d.warning.number.any() or (d.time > 1 and sim.inside() != expected):
                raise AssertionError((d.time, sim.inside(), expected, d.qpos[-14:]))
        print("PASS", expected, d.qpos[-14:])

    settle([False, False])
    for offset, expected in [(0.12, False), (0, True)]:
        sim.reset()
        d.qpos[-14:] = [
            0.55,
            -0.09,
            TABLE + H / 2 + 0.0002,
            1,
            0,
            0,
            0,
            0.55 + offset,
            -0.09,
            TABLE + H + 0.012 + L / 2,
            1,
            0,
            0,
            0,
        ]
        settle([True, expected])


if __name__ == "__main__":
    build()
    check()
