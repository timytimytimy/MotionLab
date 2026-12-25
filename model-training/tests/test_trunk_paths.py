import os
import unittest
from pathlib import Path

import mujoco as mj
import numpy as np
from joint_audit import limits
from joint_source import model
from mechanics import TRUNK, project
from path_inventory import topology
from rect_guides import candidate, scan
from trunk_clearance import NAMES, hits, meshes


def crossings(m, d, g, a, b):
    # Independent Moller-Trumbore, two sided, in local mesh coordinates.
    R = d.geom_xmat[g].reshape(3, 3)
    start = (a - d.geom_xpos[g]) @ R
    v = (b - a) @ R
    i = m.geom_dataid[g]
    first = m.mesh_faceadr[i]
    faces = m.mesh_face[first : first + m.mesh_facenum[i]]
    xyz = m.mesh_vert[m.mesh_vertadr[i] + faces].astype(float)
    x, y, z = xyz.transpose(1, 0, 2)
    u, w = y - x, z - x
    p = np.cross(v, w)
    det = np.sum(u * p, axis=1)
    valid = abs(det) > 1e-14
    q = np.cross(start - x, u)

    def ratio(t):
        return np.sum(t, axis=1) / np.where(valid, det, 1.0)

    i, j, t = ratio((start - x) * p), ratio(v * q), ratio(w * q)
    return np.sort(
        t[valid & (i >= 0) & (j >= 0) & (i + j <= 1) & (t >= 0) & (t <= 1)]
    ) * np.linalg.norm(b - a)


@unittest.skipUnless(os.getenv("MECHANICS_DIR"), "donors")
class TestPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f = Path(os.environ["MECHANICS_DIR"])
        cls.base = model(f)
        cls.m = candidate(f, cls.base, ["lumbar" + str(k) for k in range(5, 0, -1)])
        cls.bounds = limits(cls.base, f)[0]

    def test_ray(self):
        m = self.base
        d = mj.MjData(m)
        jj = [m.joint(n).id for n in TRUNK]
        lo, hi = np.array([self.bounds[j][0] for j in jj]).T
        poses = np.random.default_rng(1287).uniform(lo, hi, (19, 6))
        for q in (np.zeros(6), poses[-1]):
            d.qpos[m.jnt_qposadr[jj]] = q
            project(m, d)
            for n in NAMES:
                a, b = [d.site(v[0]).xpos for v in topology(m, m.actuator(n).id)[0]]
                observed = {g: t for g, t, _, _ in hits(m, d, meshes(m), a, b)}
                for g in meshes(m):
                    x = crossings(m, d, g, a, b)
                    self.assertEqual(bool(len(x)), g in observed)
                    if len(x):
                        self.assertAlmostEqual(x[0], observed[g], places=7)

    def test_guides(self):
        rows = list(scan(self.bounds, self.m, 65))
        self.assertEqual(sum(r["spine"] for r in rows), 0)
        self.assertLess(max(r["fd"] for r in rows), 1e-8)
        self.assertGreater(max(r["rib_mm"] for r in rows), 1.0)

    def test_neutral(self):
        lengths = []
        for m in (self.base, self.m):
            d = mj.MjData(m)
            project(m, d)
            lengths.append(d.actuator_length.copy())
        np.testing.assert_allclose(*lengths, rtol=0, atol=1e-12)
