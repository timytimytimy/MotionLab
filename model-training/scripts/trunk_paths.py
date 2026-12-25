"""Paired straight and wrapped trunk paths. No change to force parameters."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from il_boundary import allow_both_sides
from joint_audit import limits
from joint_source import model
from lumbar_chart import restore_chart
from mechanics import TRUNK, independent, project
from native_report import save
from path_inventory import topology
from side_check import correct
from trunk_clearance import NAMES, hits, meshes
from trunk_frames import variant


def direct(folder):
    m = variant(folder, straight=True, direct_il=True)
    correct(m)
    restore_chart(m, folder)
    return m


def locus(m, d, t, g, step):
    start = d.ten_wrapadr[t]
    pts = d.wrap_xpos.reshape(-1, 3)[start : start + d.ten_wrapnum[t]]
    if len(pts) == 2:
        return pts
    if len(pts) != 4:
        raise ValueError("path")
    R = d.geom_xmat[g].reshape(3, 3)
    v = (pts - d.geom_xpos[g]) @ R
    rad = m.geom_size[g, 0]
    a, b = np.arctan2(v[1:3, 1], v[1:3, 0])
    turn = (b - a + np.pi) % (2 * np.pi) - np.pi
    tang = np.array([-np.sin(a), np.cos(a)])
    if ((v[1, :2] - v[0, :2]) @ tang) * turn < 0:
        turn -= np.sign(turn) * 2 * np.pi
    arc = np.hypot(rad * turn, v[2, 2] - v[1, 2])
    expected = arc + np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[3] - pts[2])
    if abs(expected - d.ten_length[t]) > 1e-7:
        raise ValueError((expected, d.ten_length[t]))
    u = np.linspace(0, 1, max(2, int(np.ceil(arc / step)) + 1))
    loc = np.column_stack(
        [
            rad * np.cos(a + u * turn),
            rad * np.sin(a + u * turn),
            v[1, 2] + u * (v[2, 2] - v[1, 2]),
        ]
    )
    return np.vstack([pts[0], loc @ R.T + d.geom_xpos[g], pts[-1]])


def audit(folder, N=2048, step=0.002):
    m = model(folder)
    allow_both_sides(m, folder)
    u = direct(folder)
    for k in (
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_dynprm",
        "actuator_lengthrange",
        "body_mass",
        "jnt_range",
        "site_pos",
    ):
        np.testing.assert_array_equal(getattr(m, k), getattr(u, k))
    ids = np.array([m.actuator(n).id for n in NAMES])
    others = np.setdiff1d(np.arange(m.nu), ids)
    gg = [m.geom(topology(m, i)[1][0][1]).id for i in ids]
    jj = [m.joint(n).id for n in TRUNK]
    bounds, _ = limits(m, folder)
    lo, hi = np.array([bounds[j][0] for j in jj]).T
    cols = [list(independent(m)).index(j) for j in jj]
    geoms = meshes(m)
    d, e = mj.MjData(m), mj.MjData(u)
    J = np.zeros((m.nu, m.nv))

    def sample(body, data, q):
        data.qpos[body.jnt_qposadr[jj]] = q
        B = project(body, data)
        mj.mju_sparse2dense(
            J,
            data.actuator_moment,
            data.moment_rownnz,
            data.moment_rowadr,
            data.moment_colind,
        )
        return data.actuator_length[ids], J[ids] @ B[:, cols]

    for k, q in enumerate(
        np.vstack([np.zeros(6), np.random.default_rng(1287).uniform(lo, hi, (N, 6))])
    ):
        x, G = sample(m, d, q)
        y, H = sample(u, e, q)
        np.testing.assert_array_equal(
            d.actuator_length[others], e.actuator_length[others]
        )
        for j, i in enumerate(ids):
            row = dict(
                k=k,
                name=NAMES[j],
                delta_mm=1000 * (x[j] - y[j]),
                arm_mm=1000 * max(abs(G[j] - H[j])),
                thorax_mm=1000 * max(abs(G[j, 3:])),
                direct_thorax_mm=1000 * max(abs(H[j, 3:])),
            )
            for mode, body, data in [("wrap", m, d), ("direct", u, e)]:
                t = body.actuator_trnid[i, 0]
                pts = locus(body, data, t, gg[j], step)
                contact = [
                    (g, b)
                    for a, b in zip(pts, pts[1:])
                    for g, *_ in hits(body, data, geoms, a, b)
                ]
                row[mode + "_spine"] = int(
                    any(
                        body.body(body.geom_bodyid[g]).name
                        in {
                            "sacrum",
                            "lumbar1",
                            "lumbar2",
                            "lumbar3",
                            "lumbar4",
                            "lumbar5",
                            "pelvis",
                        }
                        for g, _ in contact
                    )
                )
                row[mode + "_rib"] = int(
                    any(
                        "ribcage" in body.mesh(body.geom_dataid[g]).name
                        for g, _ in contact
                    )
                )
                row[mode + "_any"] = int(bool(contact))
            yield row


def report(rows):
    for n in NAMES:
        a = [r for r in rows if r["name"] == n]
        yield dict(
            name=n,
            N=len(a),
            changed=sum(abs(r["delta_mm"]) > 1e-6 for r in a),
            **{
                k: max(abs(r[k]) for r in a)
                if k.endswith("_mm")
                else sum(r[k] for r in a)
                for k in a[0]
                if k not in ("name", "k")
            },
        )


if __name__ == "__main__":
    dst = Path(sys.argv[2])
    dst.mkdir(exist_ok=True, parents=True)
    rows = list(audit(Path(sys.argv[1]), step=float(sys.argv[3])))
    save(dst, "paths", list(report(rows)))
    save(dst, "spine", [r for r in rows if r["wrap_spine"] or r["direct_spine"]])
