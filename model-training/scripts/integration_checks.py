"""Audit out-of-family muscles and distinguish shoulder failures from torso failures."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from abdomen import mapped, reference
from body_cpu import project
from spine_load import evaluate


def inventory(m):
    d = mj.MjData(m)
    project(m, d)
    params = m.actuator_biasprm
    span = m.actuator_lengthrange
    fiber = (span[:, 1] - span[:, 0]) / (params[:, 1] - params[:, 0])
    offset = span[:, 0] - fiber * params[:, 0]
    ids = np.flatnonzero(offset < 0)
    return dict(
        total=m.nu,
        negative_intercepts=len(ids),
        active_passive=[
            m.actuator(i).name for i in ids if abs(d.actuator_force[i]) > 1e-6
        ],
        names=[m.actuator(i).name for i in ids],
    )


def main(path):
    ref = reference(path)
    with mapped(ref, "stock") as m:
        yield inventory(m)
    with mapped(ref, "curve") as m:
        yield inventory(m)
        yield dict(mode="feedback_only", **evaluate(m, 2, 0, thoracolumbar=True))
    with mapped(ref, "curve", True) as m:
        for kg in (0, 20):
            yield dict(
                mode="free_shoulders",
                **evaluate(m, 2, kg, thoracolumbar=True, online=True),
            )


if __name__ == "__main__":
    for r in main(Path(sys.argv[1])):
        print(json.dumps(r, allow_nan=False), flush=True)
