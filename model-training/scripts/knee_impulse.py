"""Audit the matched CPU67 knee trials at every integration step."""

import csv
import sys
from pathlib import Path

import numpy as np
from impulse_audit import Audit
from loaded_start import Loaded, probe, save


class Measured(Loaded):
    def __init__(self, mode):
        super().__init__(mode)
        self.meter = Audit()
        self.before_step = self.meter.before

    def observe(self, m, d, t):
        super().observe(m, d, t)
        self.meter.after(m, d, t)
        np.testing.assert_allclose(
            self.samples[-1].sum(0) * m.opt.timestep,
            self.meter.records[-1][1],
            atol=1e-10,
            rtol=0,
        )


def summarize(records, ms, mode):
    a = np.asarray(records)
    if a.shape != (round(100 / ms), 8, 3) or not np.isfinite(a).all():
        raise ValueError("invalid steps")
    for start, end in ((0, 10), (10, 90), (90, 100), (0, 100)):
        x = a[round(start / ms) : round(end / ms)]
        p, s, g, r, f, v, tr, _ = x.sum(0)
        err = p - s - g
        np.testing.assert_allclose(err, r + f + v + tr, atol=1e-8, rtol=0)
        for i, k in enumerate("xyz"):
            yield {
                "ms": ms,
                "mode": mode,
                "start": start,
                "end": end,
                "axis": k,
                "delta_Ns": p[i],
                "ground_Ns": s[i],
                "gravity_Ns": g[i],
                "residual_Ns": err[i],
                "root_Ns": r[i],
                "solver_Ns": f[i],
                "velocity_Ns": v[i],
                "transport_Ns": tr[i],
                "sum_abs_error_Ns": np.abs(x[:, 0, i] - x[:, 1, i] - x[:, 2, i]).sum(),
            }


def run(folder, lib, ms, mode, ref):
    a = Measured(mode)
    stats, _ = probe(folder, lib, ms, 90, True, True, equilibrium="static", audit=a)
    path = ref / f"loaded_{mode}_{ms:g}.csv"
    with path.open() as f:
        baseline = list(csv.DictReader(f))
    for old, new in zip(baseline, a.report(stats), strict=True):
        if old["side"] != new["side"] or old["mode"] != mode:
            raise ValueError("identity")
        for k in (
            "from_ms",
            "to_ms",
            "target_x",
            "target_y",
            "target_z",
            "actual_x",
            "actual_y",
            "actual_z",
            "z_end_mm",
            "initial_contacts",
        ):
            np.testing.assert_allclose(
                float(old[k]), new[k], rtol=1e-6, atol=1e-5, err_msg=k
            )
    return list(summarize(a.meter.records, ms, mode))


if __name__ == "__main__":
    folder, lib, ref, out, step, mode = sys.argv[1:]
    save(
        Path(out),
        f"impulse_{mode}_{step}",
        run(Path(folder), lib, float(step), mode, Path(ref)),
    )
