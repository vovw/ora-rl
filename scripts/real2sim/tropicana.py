"""Build the offline Tropicana 500 ml scene from the calibrated YAM setup."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "ora_sim/ora_tropicana_scene"
# Millimetres above the table and radius. Empty capped PET bottles.
# Side-reference silhouette scaled to 66 mm at the widest shoulder.
# Bottle bottom y~1230, label y~1140..695, waist y~450, cap y~290..184.
BASE = [(0, 25), (1, 27), (4, 29), (9, 30.5), (14, 31), (18, 31)]
LABEL = [(18, 31), (107, 32.7)]
SHOULDER = [
    (107, 32.7),
    (113, 33),
    (119, 32.8),
    (125, 31.9),
    (131, 30),
    (137, 26.9),
    (142, 23.7),
    (146, 21.6),
    (150, 20.2),
    (154, 19.6),
    (157, 19.5),
    (160, 19.6),
    (164, 20),
    (168, 20.7),
    (172, 21.3),
    (175, 21.6),
    (177, 21.3),
    (178.5, 20),
    (180, 17.8),
    (181, 15.5),
    (187, 15.5),
    (189, 15.5),
]
# Contact cylinders follow the mean silhouette, excluding fine molded details.
BANDS = [
    (0, 4, 27),
    (4, 10, 30),
    (10, 36, 31),
    (36, 78, 31.8),
    (78, 107, 32.6),
    (107, 122, 33),
    (122, 129, 31.7),
    (129, 134, 29.8),
    (134, 139, 27),
    (139, 144, 24),
    (144, 149, 21.6),
    (149, 153, 20.1),
    (153, 161, 19.5),
    (161, 166, 20),
    (166, 171, 20.8),
    (171, 178, 21.5),
    (178, 181, 18.8),
    (181, 189, 15.5),
    (189, 210, 18.5),
]


def build(mass_g=30):
    base = ROOT / "ora_sim/ora_eval_scene"
    shutil.copytree(base / "assets", OUT / "assets", dirs_exist_ok=True)
    shutil.copy2(base / "lenses.json", OUT / "lenses.json")
    scene = ET.parse(base / "scene.xml")
    scene.getroot().set("model", "YAM Tropicana 500 ml pair")
    scene.find("visual/quality").set("shadowsize", "2048")
    scene.find("visual/headlight").set("ambient", ".42 .415 .41")
    assets = scene.find("asset")
    for asset in list(assets):
        if asset.get("name", "").startswith("profile_"):
            assets.remove(asset)
    ET.SubElement(assets, "material", name="clear_pet", rgba=".89 .96 1 .115", specular=".95", shininess=".6")
    for i, kind in enumerate(["guava", "mixed"], 1):
        body = scene.find(f'.//body[@name="bottle_{i}"]')
        for geom in list(body.findall("geom")):
            body.remove(geom)

        def visual(**kw):
            ET.SubElement(body, "geom", mass="0", contype="0", conaffinity="0", **kw)

        for lo, hi, r in BANDS:
            ET.SubElement(
                body,
                "geom",
                {"class": "task_bottle"},
                type="cylinder",
                size=f"{r / 1000} {(hi - lo) / 2000}",
                pos=f"0 0 {(hi + lo) / 2000}",
                mass=str(mass_g / 1000 * (hi - lo) / 210),
                rgba="0 0 0 0",
            )
        ET.SubElement(assets, "texture", name=kind, type="2d", file=kind + "_rgb.png")
        ET.SubElement(assets, "material", name=kind, texture=kind, specular=".16", shininess=".35")
        # Limit the packaging photo to the printed sleeve, leaving the PET clear.
        for section, profile in [
            ("base", BASE),
            ("label", LABEL),
            ("shoulder", SHOULDER),
            ("rim", [(104, 32.85), (107, 32.85)]),
        ]:
            name = f"{kind if section == 'label' else 'pet'}_{section}"
            if i == 1 or section == "label":
                mesh = ET.SubElement(assets, "mesh", name=name)
                verts, tex, faces = [], [], []
                for j, (h, r) in enumerate(profile):
                    for k in range(96):
                        a = k * math.tau / 96
                        radius = r
                        if section == "shoulder" and 142 < h < 169:
                            # Rounded vertical indentations fade out at both ends.
                            fade = math.sin(math.pi * (h - 142) / 27)
                            radius -= 0.85 * fade * max(0, math.cos(8 * a)) ** 4
                        if section == "base" and h < 14:
                            radius -= 1.6 * (1 - h / 14) * (1 + math.cos(6 * a)) / 2
                        verts.extend([-radius * math.cos(a) / 1000, -radius * math.sin(a) / 1000, h / 1000])
                        if section == "label":
                            u = 0.498 + 0.147 * (r / 33) * math.sin(a)
                            v = 0.909 - (h - 18) * 0.306 / 89
                            tex.extend([u, v])
                        if j:
                            x = (j - 1) * 96 + k
                            y = (j - 1) * 96 + (k + 1) % 96
                            faces.extend([x, y, x + 96, y, y + 96, x + 96])
                for key, vals in [("vertex", verts), ("texcoord", tex), ("face", faces)]:
                    if vals:
                        mesh.set(key, " ".join(f"{x:.8g}" for x in vals))
            if section == "rim":
                visual(type="mesh", mesh=name, rgba=".25 .52 .105 1" if kind == "guava" else ".97 .49 .035 1")
            else:
                visual(type="mesh", mesh=name, material=kind if section == "label" else "clear_pet")
        for z, rad, half, c in [
            (0.65, 24, 0.65, ".89 .96 1 .18"),
            (182, 16.4, 0.55, ".89 .97 1 .35"),
            (185, 16.1, 0.5, ".89 .97 1 .32"),
            (188.5, 18.5, 0.55, ".89 .97 1 .46"),
            (191, 18.5, 2, ".015 .39 .205 1"),
            (194, 18.1, 1, ".01 .27 .165 1"),
            (195.5, 18.5, 0.5, ".02 .51 .31 1"),
            (202, 18.2, 6, ".025 .45 .23 1"),
            (208.5, 17.9, 0.5, ".035 .54 .32 1"),
            (209.5, 17.2, 0.5, ".035 .65 .45 1"),
        ]:
            visual(type="cylinder", pos=f"0 0 {z / 1000}", size=f"{rad / 1000} {half / 1000}", rgba=c)
    scene.write(OUT / "scene.xml")


if __name__ == "__main__":
    build()
