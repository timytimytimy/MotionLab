"""Connected surface components and exact segment intersections, not solid depth."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from joint_audit import limits
from joint_source import model
from mechanics import TRUNK, project
from native_report import save
from path_inventory import topology
from rect_guides import NAMES, candidate
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


class Surface:
    def __init__(self, m, geom, mesh):
        self.g = m.geom(geom).id
        i = m.geom_dataid[self.g]
        if mesh not in m.mesh(i).name:
            raise ValueError("mesh")
        start = m.mesh_faceadr[i]
        faces = m.mesh_face[start : start + m.mesh_facenum[i]]
        start = m.mesh_vertadr[i]
        v = m.mesh_vert[start : start + m.mesh_vertnum[i]].astype(float)
        edges = np.sort(
            np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1
        )
        E, count = np.unique(edges, axis=0, return_counts=True)
        graph = coo_matrix((np.ones(len(E)), E.T), shape=(len(v), len(v)))
        self.n, labels = connected_components(graph, directed=False)
        self.labels = labels[faces[:, 0]]
        self.boundary = np.bincount(labels[E[count == 1, 0]], minlength=self.n)
        self.size = np.bincount(self.labels, minlength=self.n)
        self.tri = v[faces]
        self.lo = self.tri.min(1)
        self.hi = self.tri.max(1)
        self.lower = self.lo.min(0)
        self.upper = self.hi.max(0)

    def cut(self, d, a, b):
        g = self.g
        R = d.geom_xmat[g].reshape(3, 3)
        origin = (a - d.geom_xpos[g]) @ R
        v = (b - a) @ R
        low = origin + np.minimum(v, 0)
        high = origin + np.maximum(v, 0)
        if (self.upper < low).any() or (self.lower > high).any():
            return []
        ids = np.flatnonzero((self.hi >= low).all(1) & (self.lo <= high).all(1))
        if not len(ids):
            return []
        x, y, z = self.tri[ids].transpose(1, 0, 2)
        u, w = y - x, z - x
        p = np.cross(v, w)
        det = np.sum(u * p, axis=1)
        valid = abs(det) > 1e-14
        q = np.cross(origin - x, u)

        def ratio(t):
            return np.sum(t, axis=1) / np.where(valid, det, 1.0)

        i, j, t = ratio((origin - x) * p), ratio(v * q), ratio(w * q)
        idx = np.flatnonzero(
            valid & (i >= 0) & (j >= 0) & (i + j <= 1) & (t >= 0) & (t <= 1)
        )
        return sorted(
            (t[k] * np.linalg.norm(v), self.labels[ids[k]], ids[k]) for k in idx
        )

    def trace(self, d, points):
        total = 0.0
        for a, b in zip(points[::-1], points[-2::-1]):
            for x, label, face in self.cut(d, a, b):
                yield total + x, label, face
            total += np.linalg.norm(b - a)


class Rib(Surface):
    def __init__(self, m):
        super().__init__(m, "torso_geom_13", "ribcage")


def collect(folder, N=2048):
    base = model(folder)
    m = candidate(folder, base, [f"lumbar{k}" for k in range(5, 0, -1)])
    d = mj.MjData(m)
    rib = Rib(m)
    dom, _ = limits(base, folder)
    jj = [m.joint(n).id for n in TRUNK]
    lo, hi = np.array([dom[j][0] for j in jj]).T
    sites = [
        [m.site(x[0]).id for x in topology(m, m.actuator(n).id)[0]] for n in NAMES[:2]
    ]
    for k, q in enumerate(
        np.vstack([np.zeros(6), np.random.default_rng(2801).uniform(lo, hi, (N, 6))])
    ):
        d.qpos[m.jnt_qposadr[jj]] = q
        project(m, d)
        for n, pts in zip(NAMES, d.site_xpos[sites]):
            cuts = list(rib.trace(d, pts))
            for order, (x, lab, f) in enumerate(cuts):
                yield dict(
                    sample=k,
                    name=n,
                    order=order,
                    part=lab,
                    face=f,
                    distance_mm=1000 * x,
                    part_faces=rib.size[lab],
                    open_edges=rib.boundary[lab],
                    parts=rib.n,
                    all_open=sum(rib.boundary),
                )


def report(rows):
    for n, j, part in sorted(set((r["name"], r["order"], r["part"]) for r in rows)):
        a = [r for r in rows if (r["name"], r["order"], r["part"]) == (n, j, part)]
        yield dict(
            name=n,
            order=j,
            part=part,
            N=len(a),
            faces=a[0]["part_faces"],
            open_edges=a[0]["open_edges"],
            total_parts=a[0]["parts"],
            all_open=a[0]["all_open"],
            neutral_mm=next((x["distance_mm"] for x in a if x["sample"] == 0), None),
            min_mm=min(x["distance_mm"] for x in a),
            max_mm=max(x["distance_mm"] for x in a),
        )


if __name__ == "__main__":
    save(Path(sys.argv[2]), "rib", list(report(list(collect(Path(sys.argv[1]))))))
