"""Private W0 development motions. Publish aggregate diagnostics only."""

import os, sys, hashlib
from pathlib import Path
import numpy as np
from arm_domain import Pair
from radius_routes import RadiusRoutes
from body_cpu import fixture
from native_report import save


def inputs(files):
    if (
        len(files) != 5
        or len({hashlib.sha256(f.read_bytes()).digest() for f in files}) != 5
    ):
        raise ValueError("five distinct development files required")
    model = fixture(False).compile()
    for file in files:
        with np.load(file, allow_pickle=False) as data:
            Q = data["qpos"].astype(float)
            if (
                float(data["frequency"]) != 100
                or data["joint_names"].tolist()
                != [model.joint(i).name for i in range(model.njnt)]
                or Q.ndim != 2
                or len(Q) < 2
                or Q.shape[1] != model.nq
                or not np.isfinite(Q).all()
            ):
                raise ValueError("input")
            yield model, Q


def audit(folder, files):
    p = Pair(folder, False)
    r = RadiusRoutes(p.m, folder / "mob7.osim")
    p.muscles = [p.o.getMuscles().get(k) for k in ("BIClong", "BICshort")]
    lo, hi = np.array(p.bounds).T
    for side in "rl":
        suffix = "" if side == "r" else "_left"
        ids = [p.m.actuator(k + suffix).id for k in ("BIClong", "BICshort")]

        def sample(q):
            p.ex.forward(
                p.d, {k + "_" + side: v for k, v in zip(p.keys, q, strict=True)}
            )
            orig = p.d.actuator_length[ids].copy()
            r.apply(p.m, p.d)
            return 1000 * np.r_[orig, p.d.actuator_length[ids], p.source(q)]

        lengths = []
        outside = 0
        steps = []
        refined = []
        for m, Q in inputs(files):
            path = Q[:, [m.joint(k + "_" + side).qposadr[0] for k in p.keys]]
            outside += np.any((path < lo) | (path > hi), axis=1).sum()
            L = np.array([sample(q) for q in path])
            lengths.append(L)
            step = abs(np.diff(L, axis=0))
            steps.append(step)
            gaps = []
            for j, i in enumerate(step.argmax(axis=0)):
                a, b = path[i : i + 2]
                x, y = L[i : i + 2, j]
                for _ in range(20):
                    c = (a + b) / 2
                    z = sample(c)[j]
                    if abs(x - z) > abs(z - y):
                        b, y = c, z
                    else:
                        a, x = c, z
                gaps.append(abs(x - y))
            refined.append(gaps)
        L = np.vstack(lengths)
        for j, name in enumerate(["fixed", "moving", "source"]):
            for k, head in enumerate(["long", "short"]):
                idx = 2 * j + k
                gap = abs(L[:, idx] - L[:, 4 + k])
                yield dict(
                    side=side,
                    route=name,
                    head=head,
                    frames=len(L),
                    outside=outside,
                    median_mm=np.median(gap),
                    p95_mm=np.percentile(gap, 95),
                    max_mm=max(gap),
                    step_mm=np.vstack(steps)[:, idx].max(),
                    refined_mm=np.max(refined, axis=0)[idx],
                )


if __name__ == "__main__":
    files = list(map(Path, os.environ["KIT_DEV_FILES"].split(os.pathsep)))
    save(Path(sys.argv[2]), "kit", list(audit(Path(sys.argv[1]), files)))
