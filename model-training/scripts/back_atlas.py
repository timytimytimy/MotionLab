"""Static BodyParts3D registration challenge, not a pressure or stiffness model."""

import hashlib
import sys
from pathlib import Path
from zipfile import ZipFile

import mujoco as mj
import numpy as np
from bar_balance import meshes, run, save
from body_cpu import fixture
from scipy.spatial import cKDTree

SHA = "ac7d9ab0b3d75b4c75445f0f39e3782f309bbb321d2191f449773107ae504793"
LEVELS = [3158, 3160, 3163, 3166, 3169, 3171, 3173, 3174, 3175, 3154, 3155, 3156]


def obj(archive, key):
    verts = []
    faces = []
    with archive.open("isa_BP3D_4.0_obj_99/FJ" + str(key) + ".obj") as f:
        for line in f:
            if line.startswith(b"v "):
                verts.append([float(x) for x in line.split()[1:]])
            if line.startswith(b"f "):
                faces.append([int(x.split(b"/")[0]) - 1 for x in line.split()[1:]])
    points = np.array(verts)[:, [1, 2, 0]] * [-1, 1, -1]
    tri = np.array(faces)
    if tri.shape[1] != 3 or tri.min() < 0 or tri.max() >= len(points):
        raise ValueError("faces")
    return points, tri


def bbox(points):
    return (points.max(0) + points.min(0)) / 2


def align(a, b, scale=True):
    # Sagittal similarity, preserve independently known lateral axis.
    u = a - a.mean(0)
    v = b - b.mean(0)
    x, y = np.linalg.svd(u[:, :2].T @ v[:, :2])[::2]
    R = np.eye(3)
    R[:2, :2] = x @ np.diag([1, np.linalg.det(x @ y)]) @ y
    factor = np.sum((u @ R) * v) / np.sum(u * u) if scale else 1.0
    if factor <= 0:
        raise ValueError("reflection")
    return R * factor, b.mean(0) - a.mean(0) @ R * factor


def first(tri, height, r=14.5):
    # First center x reaching any triangle from the posterior side.
    tri = tri[(tri[:, :, 1].min(1) <= height + r) & (tri[:, :, 1].max(1) >= height - r)]
    if not len(tri):
        return None
    if np.max(abs(tri[:, :, 2])) >= 1100:
        raise ValueError("finite shaft")
    a = tri.reshape(-1, 3)
    d = np.roll(tri, 1, axis=1).reshape(-1, 3) - a
    ok = (np.minimum(a[:, 1], a[:, 1] + d[:, 1]) <= height + r) & (
        np.maximum(a[:, 1], a[:, 1] + d[:, 1]) >= height - r
    )
    a, d = a[ok], d[ok]
    slope = np.divide(d[:, 0], d[:, 1], out=np.zeros(len(d)), where=d[:, 1] != 0)
    y = height - r * slope / np.hypot(slope, 1)
    t = np.divide(
        y - a[:, 1], d[:, 1], out=(d[:, 0] < 0).astype(float), where=d[:, 1] != 0
    )
    q = a + d * np.clip(t, 0, 1)[:, None]
    x = q[:, 0] - np.sqrt(np.maximum(0, r * r - (q[:, 1] - height) ** 2))
    i = x.argmin()
    return x[i], q[i, 2]


class Atlas:
    def __init__(self, path):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
                raise ValueError("edition")
        with ZipFile(path) as z:
            source = np.array([bbox(obj(z, i)[0]) for i in LEVELS])
            ribs = np.vstack(
                [
                    obj(z, i)[0]
                    for i in [
                        3334,
                        3336,
                        3338,
                        3340,
                        3342,
                        3344,
                        3228,
                        3229,
                        3230,
                        3231,
                        3232,
                        3233,
                    ]
                ]
            )
            skin, faces = obj(z, 2810)
            self.surfaces = {"skin": skin[faces]}
            for group, ids in [
                ("trapezius", [1520, 1521, 1554]),
                ("deltoid", [1467, 1468, 1513]),
                ("cuff", [1500, 1506]),
                ("scapula", [3384, 3279]),
            ]:
                parts = []
                for key in ids:
                    for side in [""] if group == "scapula" else ["", "M"]:
                        pts, f = obj(z, str(key) + side)
                        parts.append(pts[f])
                self.surfaces[group] = np.concatenate(parts)
        m = fixture().compile()
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        cloud = {
            n: v * 1000
            for _, n, v in meshes(
                m, d, d.body("torso").xpos, d.body("torso").xmat.reshape(3, 3)
            )
        }
        target = np.array([bbox(cloud[f"torso_geom_{13 - i}"]) for i in range(1, 13)])
        tree = cKDTree(cloud["torso_geom_13"])
        self.fits = {}
        self.report = []
        for label, scale in [("rigid", False), ("similarity", True)]:
            R, t = align(source[::2], target[::2], scale)
            self.fits[label] = R, t
            err = np.linalg.norm(source @ R + t - target, axis=1)
            dist = tree.query(ribs @ R + t)[0]
            self.report.append(
                {
                    "fit": label,
                    "scale": R[2, 2],
                    "fit_mean_mm": err[::2].mean(),
                    "test_mean_mm": err[1::2].mean(),
                    "test_max_mm": err[1::2].max(),
                    "T2_mm": err[1],
                    "T4_mm": err[3],
                    "rib_vertex_median_mm": np.median(dist),
                    "rib_vertex_p95_mm": np.percentile(dist, 95),
                }
            )
        self.cache = {}

    def inspect(self, deg, level, m, d, center, R):
        x, y, z = (center - d.body("torso").xpos) @ R * 1000
        if abs(z) > 0.001:
            raise ValueError("centering")
        for label, (A, t) in self.fits.items():
            for name, tri in self.surfaces.items():
                key = (label, level, name)
                if key not in self.cache:
                    self.cache[key] = first(tri @ A + t, y)
                p = self.cache[key]
                if p is None:
                    continue
                yield {
                    "fit": label,
                    "deg": deg,
                    "level": level,
                    "layer": name,
                    "bar_x_mm": x,
                    "bar_y_mm": y,
                    "tangent_x_mm": p[0],
                    "lateral_mm": p[1],
                    "advance_mm": x - p[0],
                }


if __name__ == "__main__":
    archive, folder, lib, source, out = sys.argv[1:]
    atlas = Atlas(Path(archive))
    Path(out).mkdir(parents=True, exist_ok=True)
    save(Path(out), "registration", atlas.report)
    save(
        Path(out),
        "envelope",
        list(run(Path(folder), lib, Path(source), geometry=atlas.inspect)),
    )
