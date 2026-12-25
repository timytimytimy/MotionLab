"""Measure solved contact impulses on the bar, separately from recruitment targets."""

import json
import sys
from pathlib import Path

import numpy as np
from hand_allocation import Exact, test


def measure(ex, s, tie):
    samples = []

    def record(m, d, t, forces):
        if t < 1500:
            return
        load = m.body("load").id
        rows = np.zeros((6, 2))
        for c, F in zip(d.contact, forces):
            a, b = m.geom_bodyid[c.geom]
            if load not in (a, b) or 0 in (a, b):
                continue
            n = m.body(a if b == load else b).name
            k = 1 if "thumb" in n else int(n[0]) if n[0] in "2345" else 0
            rows[k] += [F @ c.frame[:3], F[2] * (1 if b == load else -1)]
        samples.append(rows)

    r = test(ex, s, 10, 1, True, True, observer=record, tie=tie)
    loads = np.mean(samples, axis=0)
    np.testing.assert_allclose(loads[:, 1].sum(), r["mean_hand_N"], atol=1e-6)
    return dict(tie=tie, digits=loads.tolist(), **r)


if __name__ == "__main__":
    ex = Exact(Path(sys.argv[1]))
    for tie in (False, True):
        print(json.dumps(measure(ex, sys.argv[2], tie), allow_nan=False), flush=True)
