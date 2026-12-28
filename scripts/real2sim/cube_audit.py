"""Review physical support in a saved rollout, independently of letter orientation."""
import json
import sys
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from scripts.real2sim.cube_stack import CubeSim


def audit(ep):
    info = json.loads((ep / "result.json").read_text())
    sim = CubeSim()
    m, d = sim.model, sim.data
    names = ["cube_1", "cube_0", "cube_2"] if info["goal"] == "position" else sim.names
    ids = [m.geom(n).id for n in names]
    table = m.geom("table_plane").id
    with np.load(ep / "trace.npz") as trace:
        poses = trace["qpos"]
    best = np.zeros(2, int)
    ticks = best.copy()
    for q in poses:
        d.qpos[:] = q
        mj.mj_forward(m, d)
        contacts = {tuple(sorted(c.geom)) for c in d.contact if c.dist <= 0.0003}
        def touches(i, j):
            return tuple(sorted([i,j])) in contacts

        def free(i):
            return not any(m.body(m.geom_bodyid[g]).name.startswith(("left_", "right_"))
                           for pair in contacts if i in pair for g in pair)
        a, b, c = [d.body(n).xpos for n in names]
        pair = (touches(ids[0], table) and touches(*ids[:2]) and free(ids[0]) and free(ids[1])
                and abs(b[2]-a[2]-sim.edge) < .003)
        tower = pair and touches(*ids[1:]) and free(ids[2]) and abs(c[2]-b[2]-sim.edge) < .003
        ticks = (ticks + 1) * [pair, tower]
        best = np.maximum(best, ticks)
    report = dict(max_released_pair_seconds=round(float(best[0]/30), 2),
                  max_released_tower_seconds=round(float(best[1]/30), 2),
                  final_offset_mm=round(float(np.linalg.norm((b-a)[:2])*1000), 2),
                  final_pair=bool(ticks[0]), final_tower=bool(ticks[1]))
    print(ep.name, report)
    (ep / "support.json").write_text(json.dumps(report, indent=2))
    if report["final_pair"]:
        camera = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(m, camera)
        camera.lookat[:] = a + [0,0,.03]
        camera.azimuth = 25
        camera.elevation = -22
        camera.distance = .21
        with mj.Renderer(m, height=360, width=640) as render:
            render.update_scene(d, camera=camera)
            cv2.imwrite(str(ep / "pair.jpg"), render.render()[:,:,::-1])
        p = ep / "index.html"
        page = p.read_text()
        if 'src="pair.jpg"' not in page:
            p.write_text(page.replace('</video>', '</video><p>Final close-up of the base. '
                                      'Physical contact is checked separately from the task reward.</p>'
                                      '<img src="pair.jpg" alt="Base and second cube" style="max-width:100%">'))
    return report


if __name__ == "__main__":
    for path in sys.argv[1:]:
        audit(Path(path))
