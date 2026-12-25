"""Best vertical equilibrium under measured per-contact normal caps and zero net moment."""

import json
import sys
from pathlib import Path

import clarabel as cl
import numpy as np
import scipy.sparse as sp
from wrist_dynamics import Exact, trial


def capacity(columns, caps, *, redistribute=False):
    if not caps:
        return 0.0 if redistribute else (0.0, 0.0, 0.0)
    W = np.hstack(columns)
    n = len(caps)
    vertical = W[2]
    upper = np.sum(
        np.maximum(
            0, vertical[::3] + np.linalg.norm(vertical.reshape(-1, 3)[:, 1:], axis=1)
        )
        * caps
    )

    def solve(rows, shared=False):
        normals = np.eye(3 * n)[::3]
        budget = np.array(caps)
        if shared:
            normals = normals.sum(axis=0, keepdims=True)
            budget = np.array([sum(caps)])
        cfg = cl.DefaultSettings()
        cfg.verbose = False
        A = np.vstack([W[rows], normals, -np.eye(3 * n)])
        result = cl.DefaultSolver(
            sp.csc_matrix((3 * n, 3 * n)),
            -vertical,
            sp.csc_matrix(A),
            np.r_[np.zeros(len(rows)), budget, np.zeros(3 * n)],
            [cl.ZeroConeT(len(rows)), cl.NonnegativeConeT(len(budget))]
            + [cl.SecondOrderConeT(3) for _ in caps],
            cfg,
        ).solve()
        if str(result.status) not in ("Solved", "AlmostSolved"):
            raise ValueError(result.status)
        return float(vertical @ result.x)

    if redistribute:
        return solve([0, 1, 3, 4, 5], True)
    return upper, solve([0, 1]), solve([0, 1, 3, 4, 5])


def probe(ex, s, kg, ms):
    log = []

    def record(m, d, t, forces):
        if t % 20:
            return
        rod = m.geom("rod").id
        p = d.geom_xpos[rod]
        columns = []
        caps = []
        moment = np.zeros(3)
        for c, F in zip(d.contact, forces):
            if rod not in c.geom:
                continue
            R = c.frame.reshape(3, 3)
            N = float(R[0] @ F)
            if N <= 0:
                continue
            sign = 1 if c.geom[1] == rod else -1
            dirs = sign * R.T * np.r_[1.0, c.friction[:2]]
            columns.append(np.vstack([dirs, np.cross(c.pos - p, dirs.T).T]))
            caps.append(N)
            moment += np.cross(c.pos - p, sign * F)
        upper, balanced, full = capacity(columns, caps)
        log.append(
            dict(
                side=s,
                kg=kg,
                ms=ms,
                t=t,
                normal=sum(caps),
                upper=upper,
                balanced=balanced,
                full=full,
                redistributed=capacity(columns, caps, redistribute=True),
                moment_Nm=np.linalg.norm(moment),
            )
        )

    trial(ex, s, kg, ms, "dual", swept=True, observer=record)
    return log


if __name__ == "__main__":
    ex = Exact(Path(sys.argv[1]))
    for kg in [5, 10]:
        for r in probe(ex, sys.argv[2], kg, 1):
            print(json.dumps(r), flush=True)
