"""Join measured substep sweeps and verify the momentum balance from CSV."""

import csv
import sys
from pathlib import Path

import numpy as np


def check(rows):
    expected = {
        (m, h, i)
        for m in ("left_half", "split")
        for h in (1, 0.5, 0.25, 0.125, 0.0625)
        for i in (1, 2, 3)
    }
    for row in rows:
        key = row["method"], float(row["ms"]), int(row["window"])
        if key not in expected:
            raise ValueError("coverage")
        expected.remove(key)
        x = {k: float(v) for k, v in row.items() if k != "method"}
        if not np.isfinite(list(x.values())).all():
            raise ValueError("invalid")
        error = x["dp_z_Ns"] - x["support_z_Ns"] - x["gravity_z_Ns"]
        parts = sum(
            x[k + "_z_Ns"] for k in ("other_root", "solver", "velocity", "transport")
        )
        np.testing.assert_allclose(
            [error, parts, x["support_N"] * 0.01],
            [x["defect_z_Ns"]] * 2 + [x["support_z_Ns"]],
            atol=2e-7,
            rtol=0,
        )
    if expected:
        raise ValueError("missing cases")


if __name__ == "__main__":
    rows = []
    for p in sorted(Path(sys.argv[1]).glob("*.csv")):
        with p.open() as f:
            rows.extend(csv.DictReader(f))
    check(rows)
    out = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
