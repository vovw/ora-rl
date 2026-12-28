"""Rebuild the measured YAM Home comparison. Camera fits apply to this capture."""

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from spawn import HERE, build, color, vec  # isort: skip
import mujoco as mj
import numpy as np
from fetch_i2rt import CACHE, MANIFEST, digest
from PIL import Image


def add_yambox(root, span, mount_z):
    """Fit the pinned I2RT kinematic station in ABC coordinates."""
    for path, sha in MANIFEST["files"].items():
        asset = CACHE / Path(path).name
        if not asset.exists() or digest(asset.read_bytes()) != sha:
            raise RuntimeError("Run python3 scripts/real2sim/fetch_i2rt.py to provision the pinned YAM Box model")
    # The upstream header comment contains an XML-invalid double hyphen.
    xml = (CACHE / "yambox_linear_4310_d405_mf118.xml").read_text()
    station = ET.fromstring(xml[xml.index("<mujoco ") :])
    world = root.find("worldbody")
    arm = station.find("worldbody/body[@name='left_base']")
    right = arm.find("body[@name='right_base']")
    arm.set("pos", vec([0.2525, span / 2, mount_z]))
    right.set("pos", vec([0, -span, 0]))
    # D435 mounted on this cell replaces the reference MF118.
    arm.remove(arm.find("body[@name='top_camera']"))
    world.remove(world.find("body[@name='gate_collision']"))
    ET.SubElement(world, "camera", name="top")
    world.append(arm)
    asset = root.find("asset")
    for mesh in asset.findall("mesh"):
        asset.remove(mesh)
    root.find("compiler").set("meshdir", str(CACHE))
    root.set("model", "i2rt_yambox_d435_home")
    for mesh in station.findall("asset/mesh"):
        if mesh.get("name") != "mf118_top":
            mesh.set("file", Path(mesh.get("file")).name)
            asset.append(mesh)
    # The upstream MJCF supplies kinematics. Keep the measured pose under gravity
    # for the preview, using the existing position actuators.
    for body in arm.iter("body"):
        body.set("gravcomp", "1")
    for geom in arm.iter("geom"):
        geom.set("rgba", ".115 .125 .135 1")
    for site in arm.iter("site"):
        site.set("rgba", "0 0 0 0")
    root.remove(root.find("equality"))
    root.append(station.find("equality"))
    root.append(station.find("contact"))
    for side in ("left", "right"):
        # The convex hulls of each mounting flange and its first link overlap.
        ET.SubElement(root.find("contact"), "exclude", body1=f"{side}_base", body2=f"{side}_link1")
        world.remove(world.find(f"body[@name='{side}_arm']"))
        root.find(f"actuator/position[@name='{side}_gripper']").attrib.update(
            joint=f"{side}_joint7", ctrlrange="0 .04695"
        )
        optical = arm.find(f".//body[@name='{side}_camera']")
        # The optical body is in OpenCV axes. MuJoCo looks down local -Z.
        ET.SubElement(optical, "camera", name=side, quat="0 1 0 0")


def make(config, q):
    # Reuse the table and open box from the standalone generator.
    box = config["box"]
    wall = box["wall_mm"]
    inside = np.array(box["outside_xyz_mm"]) - wall * np.array([2, 2, 1])
    scene = build({**config, "box": dict(box, inside_xyz_mm=inside)}, fixtures_only=True)
    root = scene.getroot()
    world = root.find("worldbody")

    surface = config["table"]["surface_z_mm"] / 1000
    mount_z = config["arm_mount_z_mm"] / 1000
    span = config["arm_spacing_mm"] / 1000
    # The ABC base mesh includes an old tabletop coplanar with this slab.
    world.remove(world.find("geom[@mesh='base_visual_gate']"))
    # Relocate ABC's stock boundary geoms to the edges of the measured slab.
    x, y = np.array(config["table"]["center_xy_mm"]) / 1000
    dx, dy, _ = np.array(config["table"]["size_xyz_mm"]) / 2000
    for side, center, size in [
        ("back", [x + dx + 0.005, y, 1], [0.005, dy, 1]),
        ("left", [x, y + dy + 0.005, 1], [dx, 0.005, 1]),
        ("right", [x, y - dy - 0.005, 1], [dx, 0.005, 1]),
    ]:
        for suffix in ("", "_collision"):
            world.find(f"geom[@name='{side}_wall{suffix}']").attrib.update(pos=vec(center), size=vec(size))
    add_yambox(root, span, mount_z)
    for i, b in enumerate(config["upright"], 1):
        pos = (np.array(config["table"]["center_xy_mm"]) + b["xy_mm"]) / 1000
        body = ET.SubElement(world, "body", name=f"bottle_{i}", pos=vec([*pos, surface + 0.0005]))
        ET.SubElement(body, "freejoint", name=f"bottle_{i}_joint")
        profile = np.array(b["profile_mm"]) / 1000
        # Separate simple collision solids from the lathed display surfaces.
        sections = np.asarray(b["collision_sections_mm"]) / 1000
        heights = np.diff(np.r_[0, sections[:, 0]])
        weights = heights * sections[:, 1]  # thin-shell approximation
        if np.any(heights <= 0) or not np.isclose(sections[-1, 0], profile[-1, 0]):
            raise ValueError("Collision sections must cover the bottle height")
        for j, ((z1, r), height, frac) in enumerate(zip(sections, heights, weights / weights.sum(), strict=True)):
            z0 = z1 - height
            ET.SubElement(
                body,
                "geom",
                type="cylinder",
                size=vec([r, (z1 - z0) / 2]),
                pos=vec([0, 0, (z0 + z1) / 2]),
                mass=str(b["mass_g"] * frac / 1000),
                rgba="0 0 0 0",
                **{"class": "task_bottle"},
            )
        for j, points in enumerate((profile[:-1], profile[-2:])):
            # Closed rings, triangulated to preserve the waist of the orange bottle.
            n = 48
            verts = [[r * np.cos(a), r * np.sin(a), z] for z, r in points for a in np.arange(n) * 2 * np.pi / n]
            faces = []
            for row in range(len(points) - 1):
                for k in range(n):
                    u = row * n + k
                    v = row * n + (k + 1) % n
                    faces.extend([[u, v, u + n], [v, v + n, u + n]])
            last = len(verts) - n
            for k in range(1, n - 1):
                faces.extend([[0, k + 1, k], [last, last + k, last + k + 1]])
            name = f"profile_{i}_{j}"
            ET.SubElement(root.find("asset"), "mesh", name=name, vertex=vec(np.ravel(verts)), face=vec(np.ravel(faces)))
            ET.SubElement(
                root.find("asset"),
                "material",
                name=name,
                rgba=color(b["cap" if j else "color"]),
                specular=".55",
                shininess=".42",
            )
            ET.SubElement(body, "geom", type="mesh", mesh=name, material=name, contype="0", conaffinity="0", mass="0")

    # Visual details only. They should not introduce extra collision contacts.
    def detail(parent, shape, pos, size, shade):
        ET.SubElement(
            parent,
            "geom",
            type=shape,
            pos=vec(pos),
            size=vec(size),
            rgba=color(shade),
            mass="0",
            contype="0",
            conaffinity="0",
        )

    detail(
        world.find("body[@name='bottle_2']"),
        "cylinder",
        [0, 0, config["upright"][1]["profile_mm"][-1][0] / 1000 + 0.0003],
        [0.013, 0.0003],
        "#95512d",
    )
    detail(world, "box", [0.2525, 0, mount_z - 0.001], [0.024, 0.23, 0.003], "#27282a")
    detail(world, "box", [0.2525, 0, mount_z + 0.0025], [0.009, 0.22, 0.0003], "#dedfee")
    for i in range(-44, 45):
        major = i % 10 == 0
        detail(
            world,
            "box",
            [0.257, i * 0.005, mount_z + 0.003],
            [0.007 if major else 0.003, 0.0016 if major else 0.00055, 0.0003],
            "#a52643" if major else "#3c4656",
        )
    bucket = world.find("body[@name='bin_container']")
    detail(bucket, "box", [0, 0, 0.004], [0.117, 0.001, 0.0004], "#66482e")
    for sign in (-1, 1):
        ET.SubElement(
            bucket,
            "geom",
            type="box",
            pos=vec([sign * 0.085, 0, 0.004]),
            size=".033 .083 .0006",
            rgba=color("#ba9269"),
            contype="0",
            conaffinity="0",
            mass="0",
        )
    world.find("geom[@name='back_wall']").set("rgba", color("#d8dcde"))
    for z in (surface + 0.01, surface + 0.44):
        ET.SubElement(
            world,
            "geom",
            type="box",
            size=vec([0.006, dy, 0.008]),
            pos=vec([x + dx - 0.006, y, z]),
            rgba=color("#aaa69d"),
            contype="0",
            conaffinity="0",
        )
    world.find("light").attrib.update(
        pos=".45 -.23 1.55", dir=".09 .1 -1", diffuse=".19 .19 .19", specular=".06 .06 .06"
    )
    root.find("visual/headlight").set("ambient", ".66 .66 .67")
    root.find("visual/quality").set("shadowsize", "4096")
    # Use the actual measured q14 to place both wrist mounts, not the ideal target.
    key = root.find("keyframe/key")

    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mj.MjData(model)
    for side, arm in zip(("left", "right"), q.reshape(2, 7)):
        for k, val in enumerate(arm[:6], 1):
            data.joint(f"{side}_joint{k}").qpos[0] = val
        # I2RT slides outward with increasing q; canonical 0 is open.
        for k in (7, 8):
            data.joint(f"{side}_joint{k}").qpos[0] = 0.04695 * np.clip(1 - arm[6], 0, 1)
    key.set("qpos", vec(data.qpos))
    key.set("ctrl", vec(data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]]))
    mj.mj_forward(model, data)
    for name, lens in config["cameras"].items():
        width, height = lens["width"], lens["height"]
        cam = root.find(f".//camera[@name='{name}']")
        if name == "top":
            cam.attrib.update(pos=vec(lens["xyz_m"]), xyaxes=vec(lens["xyaxes"]))
        cam.attrib.update(
            resolution=f"{width} {height}",
            sensorsize=vec([width * 0.005, height * 0.005]),
            focalpixel=vec([lens["fx"], lens["fy"]]),
            principalpixel=vec([(width - 1) / 2 - lens["cx"], (height - 1) / 2 - lens["cy"]]),
        )
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=Path("outputs/real2sim/real/20261219-000548-668046"))
    parser.add_argument("--out", type=Path, default=Path("outputs/home-fit"))
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    pose = json.loads((args.capture / "pose.json").read_text())
    config = json.loads((HERE / "home_fit.json").read_text())
    for spacing in dict.fromkeys([config["arm_spacing_mm"], config["reported_spacing_mm"], 620]):
        prefix = "" if spacing == config["arm_spacing_mm"] else f"{spacing}-"
        render({**config, "arm_spacing_mm": spacing}, pose["q"], args.capture, out, prefix)
    # Keep the previously published spacing-specific links current too.
    for filename in ("scene.xml", "top.png", "left.png", "right.png"):
        shutil.copyfile(out / filename, out / f"{config['arm_spacing_mm']}-{filename}")
    page = (HERE / "compare.html").read_text()
    (out / "index.html").write_text(page.replace("MEASURED_MM", str(config["reported_spacing_mm"])))


def render(config, q, capture, out, prefix):
    scene = make(config, np.array(q))
    scene.write(out / f"{prefix}scene.xml")
    m = mj.MjModel.from_xml_path(str(out / f"{prefix}scene.xml"))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    mj.mj_forward(m, d)
    for name in ("top", "left", "right"):
        src = capture / f"{name}.png"
        with Image.open(src) as photo:
            with mj.Renderer(m, height=photo.height, width=photo.width) as r:
                r.update_scene(d, camera=name)
                Image.fromarray(r.render()).save(out / f"{prefix}{name}.png")
        if not prefix:
            shutil.copyfile(src, out / f"real-{name}.png")


if __name__ == "__main__":
    main()
