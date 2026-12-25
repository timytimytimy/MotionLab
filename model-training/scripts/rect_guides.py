"""Falsification of neutral straight-line guidance rules. No fitting."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from joint_audit import limits
from joint_source import model
from lumbar_chart import restore_chart
from mechanics import TRUNK, independent, project
from native_report import save
from path_inventory import topology
from side_check import correct
from trunk_clearance import NAMES, hits, meshes
from trunk_frames import variant


def guides(base, bodies):
    d = mj.MjData(base)
    project(base, d)
    out = {}
    for s in "rl":
        a, b = [
            d.site(x[0]).xpos.copy()
            for x in topology(base, base.actuator("rect_abd_" + s).id)[0]
        ]
        out[s] = []
        prev = 0.0
        for name in bodies:
            body = d.body(name)
            f = (body.xpos[2] - a[2]) / (b[2] - a[2])
            if not prev < f < 1:
                raise ValueError("not between attachments")
            out[s].append(
                (name, body.xmat.reshape(3, 3).T @ (a + f * (b - a) - body.xpos))
            )
            prev = f
    return out


def candidate(folder, base, bodies):
    m = variant(folder, straight=True, direct_il=True, guides=guides(base, bodies))
    correct(m)
    restore_chart(m, folder)
    return m


def scan(bounds, m, N=2048, seed=1287):
    d = mj.MjData(m)
    indices = meshes(m)
    jj = [m.joint(n).id for n in TRUNK]
    cols = [list(independent(m)).index(j) for j in jj]
    ids = [m.actuator(n).id for n in NAMES[:2]]
    sites = [[m.site(x[0]).id for x in topology(m, i)[0]] for i in ids]
    J = np.zeros((m.nu, m.nv))

    def sample(q):
        d.qpos[m.jnt_qposadr[jj]] = q
        B = project(m, d)
        mj.mju_sparse2dense(
            J, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind
        )
        return d.actuator_length[ids], J[ids] @ B[:, cols]

    lo, hi = np.array([bounds[j][0] for j in jj]).T
    for k, q in enumerate(
        np.vstack([np.zeros(6), np.random.default_rng(seed).uniform(lo, hi, (N, 6))])
    ):
        fd = np.zeros(2)
        if k % 64 == 0:
            h = 1e-6
            check = np.stack(
                [
                    (sample(q + v)[0] - sample(q - v)[0]) / (2 * h)
                    for v in np.eye(6) * h
                ],
                axis=1,
            )
            fd = np.max(abs(sample(q)[1] - check), axis=1)
        L, G = sample(q)
        for j, pts in enumerate(d.site_xpos[sites]):
            vec = np.diff(pts, axis=0)
            lens = np.linalg.norm(vec, axis=1)
            if abs(lens.sum() - L[j]) > 1e-10:
                raise ValueError("length")
            unit = vec / lens[:, None]
            bends = np.sum(unit[1:] * unit[:-1], axis=1)
            spine = False
            rib = 0.0
            for idx, (a, b) in enumerate(zip(pts, pts[1:])):
                for g, t, z, w in hits(m, d, indices, a, b):
                    if "ribcage" in m.mesh(m.geom_dataid[g]).name:
                        rib = max(rib, z + w + sum(lens[idx + 1 :]))
                    else:
                        spine = True
            yield dict(
                k=k,
                name=NAMES[j],
                spine=int(spine),
                rib_mm=1000 * rib,
                bend_deg=np.rad2deg(np.arccos(np.clip(min(bends, default=1.0), -1, 1))),
                length_mm=1000 * L[j],
                min_piece_mm=1000 * min(lens),
                fd=fd[j],
                FE_mm=1000 * G[j, 0],
                T12_mm=1000 * G[j, 3],
            )


def evaluate(folder, mode, N=2048, seed=1287):
    base = model(folder)
    names = {
        "direct": [],
        "abdomen": ["Abdomen"],
        "segment": [f"lumbar{k}" for k in range(5, 0, -1)],
    }
    m = candidate(folder, base, names[mode])
    dom, _ = limits(base, folder)
    rows = list(scan(dom, m, N, seed))
    for n in NAMES[:2]:
        a = [r for r in rows if r["name"] == n]
        yield dict(
            mode=mode,
            name=n,
            N=len(a),
            spine=sum(r["spine"] for r in a),
            fold=sum(r["bend_deg"] > 90 for r in a),
            max_bend=max(r["bend_deg"] for r in a),
            rib_mm=max(r["rib_mm"] for r in a),
            min_piece=min(r["min_piece_mm"] for r in a),
            neutral_mm=a[0]["length_mm"],
            min_mm=min(r["length_mm"] for r in a),
            max_mm=max(r["length_mm"] for r in a),
            max_fd=max(r["fd"] for r in a),
            reversed_FE=sum(r["FE_mm"] * a[0]["FE_mm"] < 0 for r in a),
            reversed_T12=sum(r["T12_mm"] * a[0]["T12_mm"] < 0 for r in a),
        )


if __name__ == "__main__":
    mode = sys.argv[3]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1287
    save(Path(sys.argv[2]), mode, list(evaluate(Path(sys.argv[1]), mode, seed=seed)))
