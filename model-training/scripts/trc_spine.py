"""Refit the existing T12-L1 axes at the five bottom frames. Not a range prescription."""

import sys
from pathlib import Path

import numpy as np
from d0_chart import Source
from native_report import save
from trc_arm_start import start
from trc_feet import compare
from trc_thorax import markers, select


def run(folder, archive, src, out, dest, *, constrained=False):
    points = select(markers(archive), "front")
    rows = list(
        compare(
            folder,
            archive,
            src,
            out / "centers",
            thorax=points,
            midpoint=True,
            spine_probe=True,
            abdomen_domain=constrained,
        )
    )
    arms = list(start(folder, archive, out / "centers", out / "arms"))
    m = Source(folder).m
    for i, r in enumerate(rows, 1):
        with np.load(out / "arms" / f"dev01_{i}.npz", allow_pickle=False) as data:
            for n in ["T12_L1_FE", "T12_L1_LB", "T12_L1_AR", "flex_extension"]:
                j = m.joint(n)
                r[n] = np.degrees(data["qpos"][0, j.qposadr[0]])
    save(dest, "spine", rows)
    save(dest, "spine_arms", arms)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:6]), constrained=sys.argv[6:] == ["--constrained"])
