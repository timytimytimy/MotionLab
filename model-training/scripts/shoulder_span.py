"""Directional strength screen. No controller, no imposed limits as muscle moments."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_rollout import Body, arms, evaluate
from body_variant import AC, SC


def rows(folder, lib):
    b = Body(folder, lib, True)
    m = b.m
    d = mj.MjData(m)
    axes = [k + "_" + s for s in "rl" for k in SC + AC]
    for frac in [0.0, 0.1, 0.5, 0.9]:
        q = b.initial.copy()
        for name in axes:
            lo, hi = b.ranges[b.ex.names.index(name)]
            q[name] = lo + (hi - lo) * frac if lo == 0 else hi + (lo - hi) * frac
        d.qpos[:7] = b.root
        P, _, _ = evaluate(b.ex, d, q, np.zeros(6 + len(q)))
        b.routes.apply(m, d)
        R = arms(m, d, P)[b.ids]
        L = d.actuator_length[b.ids].copy()
        low, high = [b.equilibrate(L, x)[1] for x in (0.0, 1.0)]
        bias = P.T @ (d.qfrc_passive - d.qfrc_bias)
        for name in axes:
            i = 6 + b.ex.names.index(name)
            x = R[:, i]
            pos = np.where(x > 1e-8)[0]
            neg = np.where(x < -1e-8)[0]
            yield dict(
                frac=frac,
                axis=name,
                q=q[name],
                positive=len(pos),
                negative=len(neg),
                bias=bias[i],
                low=sum(np.minimum(x * low, x * high)),
                high=sum(np.maximum(x * low, x * high)),
                positive_names=" ".join(b.case.names[j] for j in pos),
                negative_names=" ".join(b.case.names[j] for j in neg),
            )


if __name__ == "__main__":
    data = list(rows(Path(sys.argv[1]), sys.argv[2]))
    w = csv.DictWriter(sys.stdout, fieldnames=data[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(data)
