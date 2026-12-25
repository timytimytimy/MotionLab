"""Recompute the original open-loop pitch cases with the same external target."""

import sys
from pathlib import Path

import numpy as np
from knee_native import probe
from native_report import save


def paired(folder, lib, ms, deg):
    old, a = probe(folder, lib, ms, deg, True, True, equilibrium="legacy")
    new, b = probe(folder, lib, ms, deg, True, True, equilibrium="static")
    np.testing.assert_array_equal(a[0], b[0])
    return [old, new]


if __name__ == "__main__":
    folder, lib, out, ms, deg = sys.argv[1:]
    save(
        Path(out),
        "knee_" + deg + "_" + ms,
        paired(Path(folder), lib, float(ms), int(deg)),
    )
