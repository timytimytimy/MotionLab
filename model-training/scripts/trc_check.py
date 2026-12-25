"""Audit donor-domain replay on the selected development repeats without changing physics."""

import sys
from pathlib import Path

import numpy as np
import opensim as osim
from d0_chart import Source
from d0_trc import intervals, read
from native_report import save


def source_bounds(rig):
    bounds = {n: rig.domains[n] * f for n, f in rig.factors.items()}
    for n, (master, scale) in rig.dep.items():
        bounds[n] = np.sort(rig.domains[master] * scale)
    return {n: np.sort(v) for n, v in bounds.items()}


def audit(folder, private, archive, count):
    rig = Source(folder)
    m = rig.m
    t, p, raw, sha = read(archive)
    bounds = source_bounds(rig)
    for rep, (lo, k, hi) in enumerate(intervals(p), 1):
        ids = np.arange(lo, hi + 1)
        with np.load(private / f"dev01_{rep}.npz", allow_pickle=False) as data:
            q = data["qpos"]
            if (
                data["sha"] != sha
                or q.shape != (len(ids), m.nq)
                or not np.isfinite(q).all()
            ):
                raise ValueError("identity")
            for key, expected in [
                ("time", t[ids]),
                ("markers", raw[ids]),
                ("frames", ids + 1),
                ("source", p[ids]),
            ]:
                np.testing.assert_array_equal(data[key], expected)

        def x(n, q=q):
            return q[:, m.joint(n).qposadr[0]]

        for n, b in bounds.items():
            parent, scale = rig.dep.get(n, (n, rig.factors.get(n)))
            predicted = x(parent) / rig.factors[parent] * scale
            yield row(rep, n, x(n), predicted, m.joint(n).range, b)
        for n, (parent, fn) in rig.ex.curves.items():
            if not n.startswith("knee_angle"):
                continue
            predicted = np.array(
                [fn.calcValue(osim.Vector(1, float(v))) for v in x(parent)]
            )
            yield row(rep, n, x(n), predicted, m.joint(n).range, m.joint(n).range)
        if rep == count:
            return


def row(rep, name, v, expected, old, b):
    def outside(lim):
        return int(np.sum((v < lim[0] - 1e-8) | (v > lim[1] + 1e-8)))

    err = float(np.max(abs(v - expected)))
    if not np.isfinite(err) or err > 1e-8:
        raise ValueError(name)
    return {
        "rep": rep,
        "name": name,
        "frames": len(v),
        "host_outside": outside(old),
        "source_outside": outside(b),
        "max_abs_error": err,
        "unit": "m" if "translation" in name else "rad",
    }


if __name__ == "__main__":
    folder, private, archive, out = map(Path, sys.argv[1:5])
    save(out, "coordinates", list(audit(folder, private, archive, int(sys.argv[5]))))
