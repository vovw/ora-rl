"""Build the standalone simulator from the fitted first frame and Karma recording."""

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

root = Path(__file__).resolve().parents[2]
out = root / "outputs/home-fit/episode1/sim"
out.mkdir(exist_ok=True, parents=True)
tree = ET.parse(out.parent / "scene.xml")
compiler = tree.find("compiler")
assets = Path(compiler.get("meshdir"))
compiler.set("meshdir", "assets")
(out / "assets").mkdir(exist_ok=True)
for name in ["LICENSE", *[mesh.get("file") for mesh in tree.findall("asset/mesh[@file]")]]:
    shutil.copy2(assets / name, out / "assets" / name)
tree.find("option").attrib.update(timestep=".001", cone="elliptic", impratio="10")
tree.find("default/default[@class='task_bottle']/geom").set("friction", "2 .02 .002")
tree.find("visual/quality").attrib.update(shadowsize="1024", offsamples="1")
for geom in tree.findall(".//geom[@mesh='link2']"):
    geom.set("rgba", ".88 .9 .91 1")
tree.write(out / "scene.xml")
rows = pq.read_table(root / "outputs/real2sim/trials/bottles-20261219-013619-059653-demo/data").sort_by("index")
episode = rows.filter(rows["episode_index"].to_numpy() == 0)
q, a, t = [np.array(episode[k].to_pylist()) for k in ["observation.state", "action", "loop_seconds"]]
if len(q) != 1134 or not np.all(np.diff(t) > 0):
    raise ValueError("Unexpected episode data")
np.savez_compressed(out / "episode1.npz", q=q, action=a, t=t - t[0])
for file in ["bottle_sim.py", "plan_pick.py", "render_pick.py", "SIM.md"]:
    shutil.copy2(Path(__file__).with_name(file), out / file)
for file in ["LICENSE", "NOTICE"]:
    shutil.copy2(root / file, out / file)
for file in ["fit.json", "errors.json"]:
    shutil.copy2(out.parent / file, out / file)
