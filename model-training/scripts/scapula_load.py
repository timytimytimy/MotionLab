"""Paired candidate tests on the same independent coordinates and measured force bounds."""

import sys
from pathlib import Path

import numpy as np
from body_variant import AC, GH, SC
from chain_audit import cables
from joint_start import solve
from native_contact import Body, Exact, arms, install, mj, wrist
from native_shoulder import Bank, Extra
from shoulder_budget import separator
from shoulder_seed import Transfer, save


def scan(folder, lib, register=None):
    b = Body(folder, lib, "chart")
    extra = Extra(folder)

    def hook(spec):
        wrist(spec)
        extra.forces.update(cables(spec, folder, complete=True))
        if register:
            register(spec, extra.forces)

    ex = Exact(folder, free_shoulders="chart", probe_hook=hook)
    install(ex)
    m = ex.m
    names = list(extra.forces)
    extra.ids = [m.tendon(n).id for n in names]
    bank = Bank(folder, [n[6:-2] for n in names[::2]])
    if bank.verify() > 1e-4:
        raise ValueError("donor verification")
    transfer = Transfer(folder, chart="source")
    for deg in (15, 5, 30, 45, 60, 90):
        transfer.deg = deg
        pose = transfer(b, ex)
        d = mj.MjData(m)
        d.qpos[:7] = b.root
        B = ex.forward(d, pose)
        floor = m.geom("floor").id
        d.qpos[2] -= min(c.dist for c in d.contact if floor in c.geom)
        b.routes.apply(m, d)
        P = np.column_stack([np.eye(m.nv)[:, :6], B])
        target = b.support_target(d, P)[6:]
        M = np.vstack([arms(m, d, P)[b.ids], extra.matrix(m, d) @ P]).T[6:]
        L = d.actuator_length[b.ids].copy()
        lengths = d.ten_length[extra.ids]

        def force(high):
            a = np.empty(438)
            a[:416] = b.equilibrate(L, np.full(416, float(high)))[1]
            for j in (0, 1):
                a[416 + j :: 2] = bank.forces(lengths[j::2], 1.0 if high else 0.01)[
                    :, 0
                ]
            return a

        lo, hi = force(False), force(True)
        if not np.all(np.isfinite(M)) or np.any(hi < lo - 1e-6):
            raise ValueError("invalid force interval")
        yield deg, ex, d, pose, M, lo, hi, target, names


def cases(folder, lib, register=None):
    for deg, ex, d, pose, M, lo, hi, t, names in scan(folder, lib, register):
        for count in (436, 438):
            keep = np.r_[
                np.ones(416, dtype=bool),
                [count == 438 or "Levator" not in n for n in names],
            ]
            A = M[:, keep]
            _, _, err, bound, _ = solve(A, lo[keep], hi[keep], t)
            for s in "rl":
                ids = [ex.names.index(k + "_" + s) for k in SC + AC + GH]
                rhs = t[ids] - A[ids] @ lo[keep]
                w, _, raw = separator(A[ids], rhs)
                i = 416 + names.index("probe_LevatorScapulae_" + s)
                yield dict(
                    deg=deg,
                    side=s,
                    count=count,
                    norm=np.linalg.norm(err),
                    bound=bound,
                    gap=w @ rhs - raw * sum(hi[keep]),
                    levator_min_N=lo[i],
                    levator_max_N=hi[i],
                    levator_projection_mm=1000 * w @ M[ids, i],
                )


if __name__ == "__main__":
    save(Path(sys.argv[3]), "levator", list(cases(Path(sys.argv[1]), sys.argv[2])))
