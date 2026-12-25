"""Freeze chosen stance, toe angle and shaft x after ground-level IK."""

import json
import sys
from pathlib import Path

from stance_reach import bounds, build_probe, reference, solve


def grid(folder, record=None):
    ref = reference(folder / "lumbar.osim")
    for fixed in [False, True]:
        m = build_probe(folder / "raj.osim" if fixed else None)
        for r in solve(
            m,
            stance=True,
            avoid=True,
            domain=bounds(m, ref),
            shared=True,
            record=record,
        ):
            yield dict(knee_restored=fixed, **r)


if __name__ == "__main__":
    for r in grid(Path(sys.argv[1])):
        print(json.dumps(r), flush=True)
