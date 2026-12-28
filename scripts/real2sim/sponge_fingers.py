"""Build convex collision pieces from the two I2RT fingertips. Offline MJCF build only."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def pieces(path, visual, mirror):
    import trimesh

    mesh = trimesh.load_mesh(path)
    rot = Rotation.from_quat(np.roll(np.fromstring(visual.get("quat"), sep=" "), -1))
    sign = np.array([-1, -1, 1] if mirror else [1, 1, 1])
    # Work in mm in a common finger-local frame. The opposite jaw is rotated by 180 deg.
    mesh.vertices = 1000 * sign * (rot.apply(mesh.vertices) + np.fromstring(visual.get("pos"), sep=" "))
    if not np.allclose(mesh.bounds, [[-10, -68.285, -90.16], [57.99, 3.285, 3.683]], atol=0.03):
        raise ValueError("Unexpected fingertip STL or mounting transform")

    # Clip the original triangles before hulling. A single hull would span the
    # opening between the carriage and the two sloping legs of the finger.
    def part(label, x=(-12, 60), y=(-70, 5), z=(-92, 5)):
        clipped = mesh
        for axis, (lo, hi) in zip(np.eye(3), (x, y, z), strict=True):
            for direction, level in ((axis, lo), (-axis, -hi)):
                if np.min(clipped.vertices @ direction) < level:
                    v, f, *_ = trimesh.intersections.slice_faces_plane(
                        clipped.vertices, clipped.faces, direction, direction * level
                    )
                    clipped = trimesh.Trimesh(v, f, process=False)
        pts = np.unique(np.round(clipped.vertices, 3), axis=0)
        hull = ConvexHull(pts)
        return label, pts[hull.vertices] * sign * 0.001

    yield part("slider", x=(-12, 10), z=(-15.816, -0.618))
    yield part("teeth", x=(9.999, 18), y=(-43.001, 4), z=(-6.816, 4))
    yield part("lip_a", x=(-12, -1.99), z=(-0.616, 4))
    yield part("lip_b", x=(4.98, 10), z=(-0.616, 4))
    yield part("mount", x=(9.99, 37), y=(-70, -47.9), z=(-17.316, -10.818))
    yield part("bridge", y=(-70, -47.6), z=(-20.817, -17.318))
    yield part("heel", x=(-12, 10), y=(-70, -47.8), z=(-17.318, -15.818))
    yield part("web", y=(-58.25, -46.8), z=(-30.815, -20.817))
    yield part("web_a", x=(-12, 7.5), y=(-70, -58.24), z=(-30.815, -20.817))
    yield part("web_b", x=(36.2, 60), y=(-70, -58.24), z=(-30.815, -20.817))
    yield part("leg_a", x=(-12, 24), z=(-75.39, -30.818))
    yield part("leg_b", x=(24, 60), z=(-75.39, -30.818))
    yield part("pad", z=(-92, -75.39))


def add_fingers(world, assets, folder):
    for jaw in ("left", "right"):
        mesh = "tip_" + jaw
        bodies = [world.find(f"body//body[@name='{arm}_{mesh}']") for arm in ("left", "right")]
        views = [b.find(f"geom[@mesh='{mesh}']") for b in bodies]
        for view in views:
            view.attrib.update(contype="0", conaffinity="0", mass="0")
        for label, points in pieces(folder / (mesh + ".stl"), views[0], jaw == "right"):
            name = f"{mesh}_{label}"
            ET.SubElement(assets, "mesh", name=name, vertex=" ".join(f"{n:.8g}" for n in points.flat))
            for b in bodies:
                ET.SubElement(
                    b,
                    "geom",
                    name=b.get("name") + "_" + label,
                    type="mesh",
                    mesh=name,
                    group="3",
                    rgba="0 0 0 0",
                    mass="0",
                    contype="1",
                    conaffinity="1",
                    margin="0",
                    gap="0",
                )
