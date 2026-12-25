"""Straight-arm IK using the two wrist rows and donor ROM intersection."""

import json
import sys
from pathlib import Path

import numpy as np
import opensim as os
from clear_reach import bounds, pairs, reference, solve
from exact_joints import Exact
from joint_source import armature


class SourceReach:
    def __init__(self, folder, derived=False):
        ex = Exact(folder, shaft=True)
        self.m = ex.m
        if derived:
            from source_envelope import envelope

            # Retain master bounds for the IK inputs, including both wrist inputs.
            for r in envelope(ex):
                if r["master"].startswith("knee"):
                    self.m.joint(r["name"]).range[:] = r["image"]
        self.curves = [
            (self.m.joint(k).qposadr[0], self.m.joint(n).qposadr[0], f)
            for k, (n, f) in ex.curves.items()
        ]
        self.domain = {}
        for g in ("arm", "leg"):
            o, _ = armature(folder, g)
            for c in o.getCoordinateSet():
                name = (
                    c.getName()
                    .removesuffix("_r")
                    .replace("elbow_flexion", "elbow_flex")
                )
                self.domain[name] = (c.getRangeMin(), c.getRangeMax())

    def apply(self, d):
        q = d.qpos
        values = [f.calcValue(os.Vector(1, q[j])) for _, j, f in self.curves]
        for (i, _, _), v in zip(self.curves, values):
            q[i] = v


def run(folder, derived=False):
    source = SourceReach(folder, derived)
    m = source.m
    distance = pairs(m)
    stats = {}

    def watch(m, d, h):
        stats[h] = min(distance(m, d)) * 1000

    for r in solve(
        m,
        stance=True,
        avoid=True,
        domain=bounds(m, reference(folder / "lumbar.osim")),
        shared=True,
        heights=np.linspace(0.225, 0.325, 11),
        separation=distance,
        straight_target=True,
        source_chart=source,
        record=watch,
    ):
        yield dict(pair_min_mm=stats[r["height_m"]], **r)


if __name__ == "__main__":
    for r in run(Path(sys.argv[1]), "derived" in sys.argv):
        print(json.dumps(r), flush=True)
