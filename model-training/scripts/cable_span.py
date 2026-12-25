"""Directional upper bound from donor cables, no new actuators or transferred gains."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_rollout import Body
from body_variant import AC, SC
from chain_audit import cables
from exact_joints import Exact


def overlay(folder, lib):
    ref = Body(folder, lib, True)
    forces = {}
    ex = Exact(
        folder,
        free_shoulders=True,
        probe_hook=lambda spec: forces.update(cables(spec, folder)),
    )
    m = ex.m
    assert m.nu == 416 and ex.names == ref.ex.names
    d = mj.MjData(m)
    axes = [k + "_" + s for s in "rl" for k in SC + AC]
    for frac in [0.0, 0.1, 0.5, 0.9]:
        q = ref.initial.copy()
        for name in axes:
            lo, hi = ref.ranges[ex.names.index(name)]
            q[name] = lo + (hi - lo) * frac if lo == 0 else hi + (lo - hi) * frac
        B = ex.forward(d, q)
        J = np.empty((m.ntendon, m.nv))
        mj.mju_sparse2dense(J, d.ten_J, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind)
        for axis in axes:
            names = [n for n in forces if n.endswith(axis[-2:])]
            ids = [m.tendon(n).id for n in names]
            arm = -J[ids] @ B[:, ex.names.index(axis)]

            def length(h):
                ex.forward(d, {**q, axis: q[axis] + h})
                return d.ten_length[ids].copy()

            fd = (length(-1e-6) - length(1e-6)) / 2e-6
            tau = arm * np.array([forces[k] for k in names])
            yield dict(
                frac=frac,
                axis=axis,
                fd_m=max(abs(arm - fd)),
                added_low=sum(np.minimum(0.0, tau)),
                added_high=sum(np.maximum(0.0, tau)),
                positive=" ".join(k for k, v in zip(names, arm) if v > 1e-8),
            )


if __name__ == "__main__":
    data = list(overlay(Path(sys.argv[1]), sys.argv[2]))
    w = csv.DictWriter(sys.stdout, fieldnames=data[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(data)
