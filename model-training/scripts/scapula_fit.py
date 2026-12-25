"""Cross-model rigid attachment registration. No reactions applied to runtime."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from joint_source import host, local
from scapula_load import AC, GH, SC, Exact, mj, save, scan
from scapula_reference import Girdle, transform
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation
from shoulder_budget import separator

PAIRS = {
    "thorax": [
        ("PectoralisMajorThorax_M", "PECM2", 4),
        ("PectoralisMajorThorax_I", "PECM3", 4),
        ("LatissimusDorsi_S", "LAT1", 6),
        ("LatissimusDorsi_M", "LAT2", 6),
    ],
    "clavicle": [
        ("DeltoideusClavicle_A", "DELT1", 4),
        ("PectoralisMajorClavicle_S", "PECM1", 4),
    ],
    "scapula": [
        ("DeltoideusScapula_M", "DELT2", 4),
        ("DeltoideusScapula_P", "DELT3", 1),
        ("Coracobrachialis", "CORB", 1),
        ("TeresMajor", "TMAJ", 4),
        ("BIC_long", "BIClong", 1),
        ("BIC_brevis", "BICshort", 1),
        ("TRIlong", "TRIlong", 1),
        ("TeresMinor", "TMIN", 3),
    ],
}
HOLD = {"LAT2", "PECM1", "BICshort", "TMIN", "TRIlong"}


def rigid(x, y):
    a = x.mean(0)
    b = y.mean(0)
    U, s, V = np.linalg.svd((y - b).T @ (x - a))
    if s[1] < 1e-10:
        raise ValueError("collinear")
    R = U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V
    return R, b - R @ a


def vector(node, key):
    return np.fromstring(node.findtext(key), sep=" ")


class Fit:
    def __init__(self, folder):
        g = Girdle(folder)
        doc = ET.parse(folder / "shoulder.osim")
        j = doc.find(".//ScapulothoracicJoint")
        self.r = vector(j, "thoracic_ellipsoid_radii_x_y_z")
        self.o, self.p = [
            vector(f, "translation") for f in j.findall("./frames/PhysicalOffsetFrame")
        ]
        self.Q = Rotation.from_euler(
            "XYZ", vector(j.find("./frames/PhysicalOffsetFrame"), "orientation")
        ).as_matrix()
        self.controls = []
        for i in range(9):
            g.pose(0.1 * np.eye(9)[i])
            a, R = local(
                *[
                    transform(g.o.getBodySet().get(n), g.s)
                    for n in ("thorax", "scapula")
                ]
            )
            self.controls.append(abs(self.radius(a + R @ self.p) - 1))
        if max(self.controls) > 1e-7:
            raise ValueError("donor surface")
        ex = Exact(folder, free_shoulders="chart")
        m = ex.m
        d = mj.MjData(m)
        ex.forward(d, {})
        self.rows = []
        self.maps = {}
        for body, pairs in PAIRS.items():
            dest = body if body == "thorax" else body + "_r"
            x, R = host(d, dest)

            def anchor(key):
                return R.T @ (d.xanchor[m.joint(key + "_r").id] - x)

            data = []
            for key, source in zip(
                [SC[0], AC[0], GH[1]], ["sternoclavicular", "AC", "GlenoHumeral"]
            ):
                if source == "AC":
                    if body == "thorax":
                        continue
                    point = g.points[int(body == "scapula")]
                else:
                    node = doc.find(
                        f".//CustomJoint[@name='{source}']/frames/PhysicalOffsetFrame[@name='{body}_offset']"
                    )
                    if node is None:
                        continue
                    point = vector(node, "translation")
                data.append((source, point, anchor(key)))
            for name, label, i in pairs:
                pts = doc.findall(
                    f".//Millard2012EquilibriumMuscle[@name='{name}']//PathPoint"
                )
                point = next(
                    p
                    for p in (pts[0], pts[-1])
                    if p.findtext("socket_parent_frame") == "/bodyset/" + body
                )
                site = m.site(f"{label}_{label}-P{i}")
                if site.bodyid[0] != m.body(dest).id:
                    raise ValueError(label)
                data.append((label, vector(point, "location"), site.pos.copy()))
            a, b = zip(*[(u, v) for n, u, v in data if n not in HOLD])
            rot, t = self.maps[body] = rigid(np.array(a), np.array(b))
            for n, u, v in data:
                self.rows.append(
                    dict(
                        body=body,
                        landmark=n,
                        held=int(n in HOLD),
                        raw_mm=1000 * np.linalg.norm(u - v),
                        fit_mm=1000 * np.linalg.norm(rot @ u + t - v),
                    )
                )

    def radius(self, x):
        return np.linalg.norm((self.Q.T @ (x - self.o)) / self.r)

    def apply(self, spec, forces):
        for name in forces:
            mirror = np.array([1.0, 1.0, 1.0 if name.endswith("_r") else -1.0])
            for i in range(2):
                site = spec.site(name + str(i))
                body = site.parent.name.split("_")[0]
                R, t = self.maps[body]
                site.pos[:] = mirror * (R @ (site.pos * mirror) + t)

    def point(self, d, s, fit):
        flip = np.array([1.0, 1.0, 1.0 if s == "r" else -1.0])
        a, R = local(host(d, "thorax"), host(d, "scapula_" + s))
        p = self.p
        if fit:
            rotation, t = self.maps["scapula"]
            p = rotation @ p + t
        x = flip * (a + R @ (p * flip))
        if fit:
            rotation, t = self.maps["thorax"]
            x = rotation.T @ (x - t)
        return x


def report(folder, lib, out):
    fit = Fit(folder)
    save(out, "landmarks", fit.rows)
    rows = []
    for mode in ("raw", "registered"):
        reg = mode == "registered"
        for deg, ex, d, pose, M, lo, hi, t, names in scan(
            folder, lib, fit.apply if reg else None
        ):
            for side in "rl":
                keys = [k + "_" + side for k in SC + AC + GH]
                ids = [ex.names.index(n) for n in keys]
                A = M[ids]
                rhs = t[ids] - A @ lo
                w, _, _ = separator(A, rhs)
                x = fit.point(d, side, reg)
                normal = fit.Q @ ((fit.Q.T @ (x - fit.o)) / fit.r**2)
                normal /= np.linalg.norm(normal)

                def point(k, h):
                    ex.forward(d, {**pose, k: pose.get(k, 0) + h})
                    return fit.point(d, side, reg)

                def arm(h):
                    return np.array(
                        [normal @ (point(k, h) - point(k, -h)) / (2 * h) for k in keys]
                    )

                j = arm(1e-5)
                fd = max(abs(j - arm(5e-6)))
                ex.forward(d, pose)
                if fd > 1e-7:
                    raise ValueError("finite difference")
                matrix = A * (hi - lo)
                base = lsq_linear(matrix, rhs, bounds=(0, 1), method="bvls")
                relaxed = lsq_linear(
                    np.column_stack([matrix, j]),
                    rhs,
                    bounds=(0, np.r_[np.ones(len(lo)), np.inf]),
                    method="bvls",
                )
                if not base.success or not relaxed.success:
                    raise ValueError("fit")
                rows.append(
                    dict(
                        mode=mode,
                        deg=deg,
                        side=side,
                        radius=fit.radius(x),
                        radial_gap_mm=1000
                        * np.linalg.norm(x - fit.o)
                        * (1 - 1 / fit.radius(x)),
                        gap_Nm=w @ rhs,
                        normal_mm=w @ j * 1000,
                        fd_m=fd,
                        base_Nm=np.linalg.norm(base.fun),
                        oracle_Nm=np.linalg.norm(relaxed.fun),
                        oracle_N=relaxed.x[-1],
                        control=max(fit.controls),
                    )
                )
        save(out, "surface", rows)


if __name__ == "__main__":
    report(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
