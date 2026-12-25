"""Express virtual work in relative joint velocities, independent of elevation chart."""

import sys
from pathlib import Path
import mujoco as mj
import numpy as np
from blade_work import audit, save
from upper_direction import split


def convert(J, A, g, p):
    return tuple(np.linalg.solve(J.T, x) for x in (A, g, p))


def run(folder, lib, source, data, deg):
    ledger = []

    def transform(m, d, B, A, g, p, names):
        def angular(name):
            r = np.zeros((3, m.nv))
            mj.mj_jacBody(m, d, None, r, m.body(name).id)
            return r @ B

        t, c, s, h = map(angular, ["thorax", "clavicle_r", "scapula_r", "humerus_r"])
        Q = np.linalg.qr((c - t)[:, :2])[0]
        if abs((np.eye(3) - Q @ Q.T) @ (c - t)).max() > 1e-10:
            raise ValueError("SC residual")
        J = np.vstack([Q.T @ (c - t), s - c, h - s, np.eye(10)[8:]])
        D, G, P = convert(J, A, g, p)
        ids = [
            i
            for i, n in enumerate(names)
            if n.startswith("probe_") and n.endswith("_r")
        ]
        leak = lambda a: 1000 * np.linalg.norm(a[5:8, ids], axis=0).max()
        ledger.append(
            dict(
                pose=["base", "best"][len(ledger)],
                condition=np.linalg.cond(J),
                chart_mm=leak(A),
                relative_mm=leak(D),
                work_error=abs(J.T @ D - A).max(),
            )
        )
        if leak(D) > 1e-6:
            raise ValueError(ledger[-1])
        return D, G, P

    rows = list(
        audit(folder, lib, source, data, deg, inspect=split, transform=transform)
    )
    return rows, ledger


if __name__ == "__main__":
    folder, lib, source, data, out, deg = sys.argv[1:]
    rows, ledger = run(Path(folder), lib, Path(source), Path(data), int(deg))
    save(Path(out), "relative_" + deg, rows)
    save(Path(out), "chart_" + deg, ledger)
