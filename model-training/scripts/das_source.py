"""DAS3 donor only. Anatomical coordinates and reactions are never applied to the host."""

import hashlib
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import opensim as osim
from joint_source import local, transform
from native_report import save
from scipy.linalg import null_space
from scipy.spatial.transform import Rotation

# Source: dasproject/DAS3 d6f2ff0d49ada37bd6c3c1edbacc101ea8d9af92,
# model/das3_readosim.m and model/build/das3.al (Apache 2.0).
SHA = "65371c112f5a2f77aeac51cea1042f33a6ceb11b81255fb8347e5041429e1a17"
POINTS = np.array([[-0.1274, -0.0228, -0.0346], [-0.1257, -0.1223, -0.0275]])
ORIGIN = np.array([0.1365, 0.0206, 0.0136])
INSERT = np.array([-0.0536, -0.0009, -0.0266])


def jac(fun, q, h):
    return np.column_stack(
        [(fun(q + d) - fun(q - d)) / (2 * h) for d in h * np.eye(len(q))]
    )


class Source:
    def __init__(self, path):
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
            raise ValueError("donor revision")
        xml = ET.parse(path)
        node = xml.find(".//WrapEllipsoid[@name='serr_ant']")
        self.c = np.fromstring(node.findtext("translation"), sep=" ")
        self.r = np.fromstring(node.findtext("dimensions"), sep=" ")
        osim.Logger.setLevelString("error")
        self.m = m = osim.Model(str(path))
        self.s = m.initSystem()
        self.coords = list(m.getCoordinateSet())[:9]
        self.ms = list(m.getMuscles())
        self.base = np.array([a.getValue(self.s) for a in self.coords])
        self.bounds = np.array(
            [(a.getRangeMin(), a.getRangeMax()) for a in self.coords]
        ).T
        self.bodies = list(m.getBodySet())
        self.thorax = m.getBodySet().get("thorax")
        if (
            len(self.ms) != 138
            or m.getConstraintSet().getSize() != 0
            or not np.allclose(self.c, self.thorax.getMassCenter().to_numpy())
        ):
            raise ValueError("DAS3 geometry")
        self.bones = [
            m.getBodySet().get(k + "_r") for k in ("clavicle", "scapula", "humerus")
        ]

    def put(self, q):
        for a, x in zip(self.coords, q, strict=True):
            a.setValue(self.s, float(x), False)
        self.m.realizePosition(self.s)

    def geometry(self, q):
        self.put(q)
        root = transform(self.thorax, self.s)
        (a, R), (b, S), (c, H) = [local(root, transform(k, self.s)) for k in self.bones]
        p = b + POINTS @ S.T - self.c
        gap = ((p / self.r) ** 2).sum(axis=1) - 1
        length = np.linalg.norm(b + S @ INSERT - a - R @ ORIGIN)
        return b, S, c, H, p, gap, length

    def offsets(self, q):
        b, S, c, H, p, gap, length = self.geometry(q)

        def f(z):
            y, Y, x, X, t, g, L = self.geometry(z)
            return np.r_[
                x - c,
                Rotation.from_matrix(H.T @ X).as_rotvec(),
                y - b,
                Rotation.from_matrix(S.T @ Y).as_rotvec(),
                g - gap,
                L - length,
            ]

        return f

    def sample(self, q):
        *_, p, gap, L = self.geometry(q)
        gravity = self.m.getGravity().to_numpy()
        V = -sum(
            b.getMass()
            * (
                b.findStationLocationInGround(self.s, b.getMassCenter()).to_numpy()
                @ gravity
            )
            for b in self.bodies
        )
        return np.r_[V, gap, L, [a.getLength(self.s) for a in self.ms]]

    def loads(self, q):
        *_, p, gap, L = self.geometry(q)
        x = L - 0.0174
        ligament = 80000 * 0.5 * (x + np.hypot(x, 0.001))
        scalar = -2e4 * np.sum(self.r**2) * 0.25 * (gap - np.hypot(gap, 0.01))
        return np.r_[scalar, -ligament], np.linalg.norm(
            2 * scalar[:, None] * p / self.r**2, axis=1
        )

    def cases(self):
        for i in range(6):
            q = self.base.copy()
            if i:
                q[7] = np.deg2rad(i * 15)
            yield i, q
        rng = np.random.default_rng(42)
        for i, q in enumerate(rng.uniform(*self.bounds, (6, 9)), 6):
            yield i, q


def audit(src):
    for i, q in src.cases():
        f = src.offsets(q)
        J = jac(f, q, 1e-5)
        err = abs(jac(f, q, 5e-6) - J).max()
        loads, force = src.loads(q)
        for locked in [False, True]:
            for n in range(3):
                G = J[:6]
                if n:
                    G = np.vstack([G, J[12 : 12 + n]])
                if locked:
                    G = np.vstack([G, np.eye(9)[2]])
                N = null_space(G, rcond=1e-7)
                rank = int((np.linalg.svd(J[6:12] @ N, compute_uv=False) > 1e-7).sum())
                yield dict(
                    case=i,
                    SC_x_locked=int(locked),
                    normals=n,
                    nullity=N.shape[1],
                    blade_rank=rank,
                    fd=err,
                    TS_N=force[0],
                    AI_N=force[1],
                    ligament_N=-loads[-1],
                    GH_z_deg=np.rad2deg(q[7]),
                )


if __name__ == "__main__":
    save(Path(sys.argv[2]), "mobility", list(audit(Source(Path(sys.argv[1])))))
