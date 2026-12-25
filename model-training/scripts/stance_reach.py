"""Filter bilateral reach against sampled abdominal lengths without locking the spine."""

import json
import sys
from pathlib import Path

import mujoco as mj
from abdomen import reference
from body_cpu import project
from pull_reach import build_probe, solve


def bounds(m, ref):
    d = mj.MjData(m)
    project(m, d)
    domain = {}
    for n, r in ref.items():
        rows = r["curve"]
        scale = d.actuator_length[m.actuator(n).id] / rows[24][1]
        domain[n] = (scale * rows[0][1], scale * rows[-1][1])
    return domain


if __name__ == "__main__":
    m = build_probe()
    domain = bounds(m, reference(Path(sys.argv[1])))
    for window in (None, domain):
        for row in solve(m, True, True, stance=True, domain=window):
            print(json.dumps(row), flush=True)
