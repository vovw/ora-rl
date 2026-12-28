"""Render both start targets against the same calibrated I2RT scene."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")

import cv2
import mujoco as mj
import numpy as np

from ora.robot.poses import BOTTLE_DEMO_Q, HOME_Q
from scripts.real2sim.collect import ROOT


def main():
    folder = ROOT / "outputs/home-fit"
    out = folder / "starts"
    out.mkdir(exist_ok=True)
    model = mj.MjModel.from_xml_path(str(folder / "scene.xml"))
    data = mj.MjData(model)
    panels = []
    for key, label, pose in [
        ("default", "Playground Home", HOME_Q),
        ("bottle", "Bottle demo start", BOTTLE_DEMO_Q),
    ]:
        mj.mj_resetDataKeyframe(model, data, 0)
        for side, arm in zip(("left", "right"), pose.reshape(2, 7), strict=True):
            for k, value in enumerate([*arm[:6], 0.04695, 0.04695], 1):
                data.joint(f"{side}_joint{k}").qpos[0] = value
        mj.mj_forward(model, data)
        print(key, "contacts", data.ncon)
        panels.append(f"<section><h2>{label}</h2>")
        for name, width in [("top", 960), ("left", 640), ("right", 640)]:
            with mj.Renderer(model, height=width * 9 // 16, width=width) as r:
                r.update_scene(data, camera=name)
                path = out / f"{key}-{name}.jpg"
                if not cv2.imwrite(str(path), r.render()[:, :, ::-1]):
                    raise OSError(path)
            panels.append(f'<a href="{path.name}"><img src="{path.name}" alt="{label} {name}"></a>')
            if name != "top":
                direction = -data.cam(name).xmat.reshape(3, 3)[:, 2]
                print(
                    name,
                    "inward yaw",
                    round(np.degrees(np.arctan2(direction[1] * (-1 if name == "left" else 1), direction[0])), 1),
                )
        panels.append("</section>")
    (out / "index.html").write_text(
        """<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ora · Starting poses</title><style>
body{background:#101516;color:#eff6f5;font:16px system-ui;margin:3vw auto;width:min(94vw,1400px)}
a,h2{color:#89e2be}main{display:grid;grid-template-columns:1fr 1fr;gap:2vw}
img{width:100%;border-radius:8px}p{line-height:1.6}small{color:#b3c6c2}
</style><a href="../">← Home viewer</a><h1>YAM Box · Starting poses</h1>
<p>Each column shows the top, left wrist and right wrist cameras in order.
Both simulations use the same table, bottles and 610 mm base spacing.</p><main>"""
        + "".join(panels)
        + """</main><p>Both columns show commanded targets. The physical arms may stop within 5° per joint.
The bottle pose comes from the first observation in Ora’s public
<a href="https://ora-omni.github.io/demos/bottle-unscrew/episode.json">bottle demo log</a>.
<a href="https://ora-omni.github.io/demos/bottle-unscrew/cameras.mp4">Watch their camera feeds</a>.</p>"""
    )


if __name__ == "__main__":
    main()
