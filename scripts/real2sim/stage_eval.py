"""Stage only synthetic MJCF, meshes and camera optics for the Modal workspace."""

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
scene = ROOT / "outputs/home-fit/episode1/sim"
target = ROOT / "ora_sim/ora_eval_scene"
target.mkdir(parents=True, exist_ok=True)
shutil.copytree(scene / "assets", target / "assets", dirs_exist_ok=True)
shutil.copyfile(scene / "scene.xml", target / "scene.xml")
config = json.loads((scene / "fit.json").read_text())["calibration"]
for lens in config.values():
    lens.pop("serial", None)
(target / "lenses.json").write_text(json.dumps(config, indent=2))
