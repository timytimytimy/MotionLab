"""Measure each of the 22 source-curve errors on the actual native trajectory."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from native_contact import Exact, install, wrist
from native_report import save


def replay(folder, root):
    ex = Exact(folder, free_shoulders=True, probe_hook=wrist)
    m = ex.m
    install(ex)
    d = mj.MjData(m)
    for step in ("1", "0.5", "0.25"):
        for data in map(
            json.loads, (root / ("pair14_" + step)).read_text().splitlines()
        ):
            poses = data["qpos"]
            assert len(poses) == 501
            records = {n: [] for n in ex.curves}
            for ms, q in enumerate(poses):
                d.qpos[:] = q
                for n, (master, fn) in ex.curves.items():
                    v = d.joint(master).qpos[0]
                    u = os.Vector(1, v)
                    if master in ex.curves:
                        g = ex.curves[master][1]
                        for _ in range(5):
                            u.set(
                                0,
                                u.get(0)
                                - (g.calcValue(u) - v) / g.calcDerivative([0], u),
                            )
                        if abs(g.calcValue(u) - v) > 1e-8:
                            raise ValueError(master)
                    records[n].append(d.joint(n).qpos[0] - fn.calcValue(u))
            for n, y in records.items():
                slide = m.joint(n).type[0] == mj.mjtJoint.mjJNT_SLIDE
                y = np.array(y) * (1000 if slide else 180 / np.pi)
                k = np.argmax(abs(y))
                yield dict(
                    ms=step,
                    extra=data["extra"],
                    name=n,
                    unit="mm" if slide else "deg",
                    peak=abs(y[k]),
                    peak_ms=k,
                    final=y[-1],
                    rms=np.sqrt(np.mean(y * y)),
                )


if __name__ == "__main__":
    save(
        Path(sys.argv[3]), "curves", list(replay(Path(sys.argv[1]), Path(sys.argv[2])))
    )
