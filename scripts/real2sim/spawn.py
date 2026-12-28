"""Build a standalone MuJoCo preview from a measured layout. See README.md."""

import argparse
import json
import os
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
import abc_sim
import mujoco
import numpy as np
from PIL import Image, ImageColor

HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[1] / "ora/external/abc-rigor/abc_sim/models"


def vec(values):
    return " ".join(f"{v:.10g}" for v in values)


def color(hex_code, alpha=1):
    return vec([*(np.array(ImageColor.getrgb(hex_code)) / 255), alpha])


def build(config, *, fixtures_only=False):
    root = ET.parse(MODELS / "yam_bottles_scene.xml").getroot()
    root.find("compiler").set("meshdir", str(MODELS / "assets"))
    root.find("visual/quality").set("offsamples", "2")
    w = root.find("worldbody")
    t, box, bottles = config["table"], config["box"], config.get("bottles", [])
    if fixtures_only:
        for i in range(1, 5):
            w.remove(w.find(f"body[@name='bottle_{i}']"))
        bottles = []
    elif len(bottles) != 4:
        raise ValueError("The YAM scene expects four bottles.")
    center = np.array(t["center_xy_mm"])
    width, depth, thickness = t["size_xyz_mm"]
    surface = t["surface_z_mm"]
    # Keep the table's visible edges and its collision boundaries identical.
    for geom in (w.find("body[@name='play_table']/geom"), w.find("geom[@name='table_plane']")):
        geom.attrib.update(
            type="box",
            size=vec(np.array(t["size_xyz_mm"]) / 2000),
            pos=vec(np.r_[center, surface - thickness / 2] / 1000),
        )
    w.find("body[@name='play_table']/geom").set("rgba", color(t["color"]))
    starts = []

    def pose(body, obj, z, half, lying=False):
        x, y = center + obj["xy_mm"]
        a = np.deg2rad(obj["yaw_deg"])
        c, s = np.cos(a / 2), np.sin(a / 2)
        projected = np.abs([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ half
        if np.any(np.abs(obj["xy_mm"]) + projected > np.array([width, depth]) / 2):
            raise ValueError(f"{body.get('name')} extends beyond table")
        quat = np.array([c, -s, c, s]) / np.sqrt(2) if lying else [c, 0, 0, s]
        xyz = np.array([x, y, surface + z + 1]) / 1000
        body.attrib.update(pos=vec(xyz), quat=vec(quat))
        starts.extend([*xyz, *quat])

    # Origin at the midpoint of the full bottle length. Local +Z points to the cap.
    for i, b in enumerate(bottles, 1):
        body = w.find(f"body[@name='bottle_{i}']")
        length, radius = b["length_mm"], b["diameter_mm"] / 2
        pose(body, b, radius, [length / 2, radius], lying=True)
        start = -length / 2
        for name, fraction, scale, mass in [
            ("body", 0.76, 1, 0.60),
            ("neck", 0.16, 0.41, 0.27),
            ("cap", 0.08, 0.48, 0.13),
        ]:
            h = length * fraction
            g = body.find(f"geom[@name='b{i}_{name}']")
            g.attrib.update(
                size=vec([radius * scale / 1000, h / 2000]),
                pos=vec([0, 0, (start + h / 2) / 1000]),
                mass=str(b["mass_g"] * mass / 1000),
                rgba=color(b["cap"]) if name == "cap" else color(b["color"], 0.48),
            )
            start += h

    bucket = w.find("body[@name='bin_container']")
    for g in bucket.findall("geom"):
        bucket.remove(g)
    x, y, h = box["inside_xyz_mm"]
    d = box["wall_mm"]
    pose(bucket, box, 0, [x / 2 + d, y / 2 + d])
    parts = [("bottom", [x + 2 * d, y + 2 * d, d], [0, 0, d / 2])]
    for sign in (-1, 1):
        parts.append((f"x{sign}", [d, y + 2 * d, h], [sign * (x + d) / 2, 0, d + h / 2]))
        parts.append((f"y{sign}", [x, d, h], [0, sign * (y + d) / 2, d + h / 2]))
    volume = sum(np.prod(size) for _, size, _ in parts)
    for name, size, pos in parts:
        ET.SubElement(
            bucket,
            "geom",
            name=f"box_{name}",
            type="box",
            size=vec(np.array(size) / 2000),
            pos=vec(np.array(pos) / 1000),
            rgba=color(box["color"]),
            mass=str(box["mass_g"] / 1000 * np.prod(size) / volume),
            **{"class": "task_bin"},
        )
    key = root.find("keyframe/key[@name='home']")
    if fixtures_only:
        key.attrib.pop("qpos")
        key.attrib.pop("ctrl")
        return ET.ElementTree(root)
    # Use the same starting arm configuration as a seed-0 ABC episode.
    reference = abc_sim.make_env("throw_plastic_bottles_in_bin", render_cameras=False)
    try:
        reference.reset(seed=0)
        q = reference.data.qpos[35:].copy()
    finally:
        reference.close()
    key.set("qpos", vec([*starts, *q]))
    key.set("ctrl", vec(np.delete(q, [7, 15])))
    return ET.ElementTree(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "scene.json")
    parser.add_argument("--out", type=Path, default=Path("outputs/real2sim"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    xml = args.out / "scene.xml"
    build(json.loads(args.config.read_text())).write(xml)
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    for contact in data.contact:
        names = [model.geom(i).name for i in contact.geom]
        if contact.dist < -0.0001 and any(
            n == "table_plane" or n.startswith(("box_", "b1_", "b2_", "b3_", "b4_")) for n in names
        ):
            raise ValueError(f"Initial overlap: {[model.geom(i).name for i in contact.geom]}")
    mujoco.mj_step(model, data, nstep=round(0.5 / model.opt.timestep))
    mujoco.mj_forward(model, data)
    model.light_castshadow[:] = False
    with mujoco.Renderer(model, height=450, width=600) as renderer:
        for camera in ("top", "left", "right"):
            renderer.update_scene(data, camera=camera)
            Image.fromarray(renderer.render()).save(args.out / f"{camera}.jpg", quality=85)
    shutil.copyfile(HERE / "index.html", args.out / "index.html")
    print(f"Saved {xml} and top, left and right camera previews")


if __name__ == "__main__":
    main()
