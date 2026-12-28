"""Measure fingertip contact gaps against visible CAD triangles at recorded ticks."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from scripts.real2sim.sponge import NAMES, SCENE


class Surface:
    def __init__(self, model, geom):
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]].astype(float)
        start = model.mesh_faceadr[mesh]
        faces = model.mesh_face[start : start + model.mesh_facenum[mesh]]
        self.tri = vertices[faces]
        centers = self.tri.mean(axis=1)
        self.tree = cKDTree(centers)
        self.radius = np.linalg.norm(self.tri - centers[:, None, :], axis=2).max()

    def distance(self, p):
        # A centroid gives an upper bound. Include every triangle that could improve on it.
        bound = self.tree.query(p)[0] + self.radius
        tri = self.tri[self.tree.query_ball_point(p, bound)]
        nearest = trimesh.triangles.closest_point(tri, np.broadcast_to(p, (len(tri), 3)))
        return np.linalg.norm(nearest - p, axis=1).min()


def audit(scene, traces):
    m = mj.MjModel.from_xml_path(str(scene / "scene.xml"))
    d = mj.MjData(m)
    balls = {m.geom(n).id for n in NAMES}
    visible = {}
    surfaces = {}
    for i in range(m.ngeom):
        body = m.geom_bodyid[i]
        if "_tip_" in m.body(body).name and m.geom_rgba[i, 3] > 0 and m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
            visible[body] = i
            surfaces[i] = Surface(m, i)
    assert len(visible) == 4
    result = []
    for ep in range(1, 6):
        gaps = []
        with np.load(traces / f"ep-{ep}" / "trace.npz") as data:
            poses = data["qpos"]
        for q in poses:
            d.qpos[:] = q
            mj.mj_forward(m, d)
            for contact in d.contact:
                a, b = contact.geom
                if b in balls:
                    a, b = b, a
                if a not in balls or m.geom_bodyid[b] not in visible:
                    continue
                vis = visible[m.geom_bodyid[b]]
                point = (d.geom_xpos[a] - d.geom_xpos[vis]) @ d.geom_xmat[vis].reshape(3, 3)
                gaps.append(1000 * (surfaces[vis].distance(point) - m.geom_size[a, 0]))
        result.append(
            dict(
                episode=ep,
                contacts=len(gaps),
                max_positive_gap_mm=max([0.0, *gaps]),
                gaps_above_0_1mm=sum(bool(g > 0.1) for g in gaps),
            )
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scene", type=Path, default=SCENE)
    p.add_argument("--traces", type=Path, default=Path("outputs/sponge"))
    args = p.parse_args()
    report = audit(args.scene, args.traces)
    print(json.dumps(report, indent=2))
    if not sum(row["contacts"] for row in report) or any(row["gaps_above_0_1mm"] for row in report):
        raise SystemExit(1)
