"""Cross-check an unconstrained spherical geodesic. Feasibility probe only."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from arm_domain import Pair, series
from biceps_branch import sample
from native_report import save
from scipy.spatial.transform import Rotation
from wrap_screen import inventory


def shortest(a, b, r):
    u, v = np.linalg.norm(a), np.linalg.norm(b)
    if min(u, v) <= r:
        raise ValueError("inside")
    angle = np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)
    arc = angle - np.arccos(r / u) - np.arccos(r / v)
    if arc <= 0:
        return np.linalg.norm(a - b)
    return np.sqrt(u * u - r * r) + np.sqrt(v * v - r * r) + arc * r


def survey(folder, free, N=16):
    p = Pair(folder, free)
    direct = Pair(folder, free, biceps_skip=("shoulder",))
    m, d = p.m, p.d
    from joint_source import transform

    H = p.o.getBodySet().get("humerus")
    T = H.getWrapObject("BIClong").getTransform()
    anchors = p.o.getMuscles().get("BIClong").getGeometryPath().getPathPointSet()
    obj = ET.parse(folder / "mob7.osim").find(".//WrapEllipsoid[@name='BIClong']")

    def vec(k):
        return np.fromstring(obj.findtext(k), sep=" ")

    R = Rotation.from_euler("XYZ", vec("xyz_body_rotation")).as_matrix()
    np.testing.assert_allclose(T.p().to_numpy(), vec("translation"), atol=1e-10)
    np.testing.assert_allclose(
        R, [[T.R().get(i, j) for j in range(3)] for i in range(3)], atol=1e-10
    )
    ids, j, w, g, a, b = inventory(m)
    (i,) = np.flatnonzero((ids == m.actuator("BIClong").id) & (j == 1))
    s = w[i]
    if m.geom_type[g[i]] != mj.mjtGeom.mjGEOM_SPHERE:
        raise ValueError("sphere")
    original = m.wrap_prm[s]
    r = m.geom_size[g[i], 0]
    h = m.body("humerus_r").id
    assert h == m.geom_bodyid[g[i]]
    for n, path in enumerate(series(p, N)):
        rows = []
        for q in path:
            live = sample(p, q)[0]
            m.wrap_prm[s] = -1
            mj.mj_forward(m, d)
            auto = d.actuator("BIClong").length[0]
            m.wrap_prm[s] = original
            pts = d.site_xpos[[a[i], b[i]]]
            u, v = pts - d.geom_xpos[g[i]]
            chord = np.linalg.norm(v - u)
            geo = shortest(u, v, r)
            body = (pts - d.xpos[h]) @ d.xmat[h].reshape(3, 3)
            err = auto - sample(direct, q)[0] - (geo - chord)
            p.source(q)
            x, Q = transform(H, p.s)
            X = np.array(
                [anchors.get(k).getLocationInGround(p.s).to_numpy() for k in (1, 2)]
            )
            source = (X - x) @ Q
            mismatch = np.linalg.norm(source - body, axis=1).max()
            z = (source - vec("translation")) @ R / vec("dimensions")
            delta = z[1] - z[0]
            dist = np.linalg.norm(
                z[0] + delta * np.clip(-z[0] @ delta / (delta @ delta), 0, 1)
            )
            rows.append(
                [
                    live,
                    auto,
                    geo - chord,
                    min(np.linalg.norm(u), np.linalg.norm(v)) - r,
                    np.linalg.norm(z[0]),
                    np.linalg.norm(z[1]),
                    dist,
                    abs(err),
                    mismatch,
                ]
            )
        A = np.array(rows)
        yield dict(
            line=n,
            arc_error_mm=1000 * max(A[:, 7]),
            anchor_error_mm=1000 * max(A[:, 8]),
            live_step_mm=1000 * max(abs(np.diff(A[:, 0]))),
            auto_step_mm=1000 * max(abs(np.diff(A[:, 1]))),
            max_side_change_mm=1000 * max(abs(A[:, 1] - A[:, 0])),
            max_arc_extra_mm=1000 * max(A[:, 2]),
            min_endpoint_mm=1000 * min(A[:, 3]),
            min_P2_scaled=min(A[:, 4]),
            min_P3_scaled=min(A[:, 5]),
            chord_inside=sum(A[:, 6] < 1),
            endpoint_inside=sum(A[:, 4:6].min(axis=1) < 1),
        )


if __name__ == "__main__":
    save(
        Path(sys.argv[2]),
        sys.argv[3],
        list(survey(Path(sys.argv[1]), sys.argv[3] == "free")),
    )
