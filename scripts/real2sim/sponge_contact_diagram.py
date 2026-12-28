"""Draw a section through the original episode 4 ball center and the two closest points."""

from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.spatial import ConvexHull

from scripts.real2sim.sponge import SpongeSim


def render(out):
    s = SpongeSim()
    d, m = s.data, s.model
    tip = m.body("left_tip_left").id
    ids = np.flatnonzero(m.geom_bodyid == tip)

    def vertices(i):
        a = m.geom_dataid[i]
        start = m.mesh_vertadr[a]
        v = m.mesh_vert[start : start + m.mesh_vertnum[a]].astype(float)
        return (v @ d.geom_xmat[i].reshape(3, 3).T + (d.geom_xpos[i] - d.xpos[tip])) @ d.xmat[tip].reshape(3, 3) * 1000

    p = np.array([1.00098, 8.69845, -69.607])

    def hull(i):
        v = vertices(i)
        return trimesh.Trimesh(v, ConvexHull(v).simplices, process=False)

    old = hull(ids[0])
    near = trimesh.proximity.closest_point_naive(old, [p])[0][0]
    a = m.geom_dataid[ids[0]]
    start = m.mesh_faceadr[a]
    actual = trimesh.Trimesh(vertices(ids[0]), m.mesh_face[start : start + m.mesh_facenum[a]], process=False)
    real = trimesh.proximity.closest_point_naive(actual, [p])[0][0]
    norm = np.cross(real - p, near - p)
    norm /= np.linalg.norm(norm)
    up = np.array([0.0, 0.0, 1.0])
    up -= norm * norm[2]
    up /= np.linalg.norm(up)
    right = np.cross(up, norm)
    right *= np.sign(right[1])
    mat = np.stack([right, -up], axis=1)

    def cut(obj):
        v = trimesh.intersections.mesh_plane(obj, norm, p).reshape(-1, 3)
        return (v - p) @ mat

    im = np.full((632, 1376, 3), (33, 25, 18), np.uint8)
    for idx in range(2):
        origin = np.array([461 + idx * 688, 443])

        def pixel(uv):
            return np.int32(np.round(uv * 4.18 + origin))

        def label(msg, y, scale, color):
            cv2.putText(im, msg, (idx * 688 + 36, y), 0, scale, color, 2, cv2.LINE_AA)

        col = (122, 132, 255) if idx == 0 else (175, 227, 110)
        label(["Original single hull", "Corrected fingertip"][idx], 47, 0.94, (244, 246, 245))
        label(["False contact", "19.56 mm of clearance"][idx], 84, 0.7, col)
        for poly in [old] if not idx else [hull(i) for i in ids[1:]]:
            uv = cut(poly)
            if len(uv) > 2:
                cv2.fillConvexPoly(im, cv2.convexHull(pixel(uv)), col, cv2.LINE_AA)
        for line in cut(actual).reshape(-1, 2, 2):
            cv2.line(im, *pixel(line), (252, 252, 252), 2, cv2.LINE_AA)
        cv2.circle(im, origin, round(34.5 * 4.18), (73, 207, 255), -1, cv2.LINE_AA)
        cv2.putText(im, "BALL", origin + [-39, 9], 0, 1, (33, 25, 18), 2, cv2.LINE_AA)
        if idx:
            uv = (real - p) @ mat
            cv2.line(im, pixel(uv), pixel(uv * 34.5 / np.linalg.norm(uv)), (238, 238, 238), 2, cv2.LINE_AA)
        else:
            cv2.circle(im, pixel((near - p) @ mat), 10, (65, 65, 242), 3, cv2.LINE_AA)
    cv2.line(im, (688, 20), (688, 614), (69, 60, 55), 1)
    out.parent.mkdir(exist_ok=True, parents=True)
    if not cv2.imwrite(str(out), im):
        raise OSError(out)


if __name__ == "__main__":
    render(Path("outputs/sponge/ep-4/contact.jpg"))
