"""Finite difference all hand and scapula material-point maps in source coordinates."""

import sys
from pathlib import Path
import numpy as np
from bar_balance import run, save, mj


def check(deg, level, ex, d, q, axes, C, W, center):
    blocks = []
    for j in (0, 9):
        for i in (j, j + 6):
            s = "r" if j == 0 else "l"
            body = ("capitate_" if i == j else "scapula_") + s
            X = W[3:, i : i + 3]
            r = np.array([X[2, 1], X[0, 2], X[1, 0]])
            np.testing.assert_allclose(X, np.cross(r, np.eye(3)).T)
            b = d.body(body)
            R = b.xmat.reshape(3, 3).copy()
            blocks.append((body, R.T @ (center + r - b.xpos), R, i == j))
    trial = mj.MjData(ex.m)

    def pose(k, h):
        ex.forward(trial, q | {k: q[k] + h})
        values = []
        for body, p, U, rot in blocks:
            b = trial.body(body)
            R = b.xmat.reshape(3, 3)
            values.extend(b.xpos + R @ p)
            if rot:
                X = R @ U.T
                S = (X - X.T) * 0.5
                values.extend([S[2, 1], S[0, 2], S[1, 0]])
        return np.array(values)

    for h in (1e-5, 1e-6):
        actual = np.stack([(pose(k, h) - pose(k, -h)) / (2 * h) for k in axes])
        e = abs(actual - C)
        i, j = np.unravel_index(e.argmax(), e.shape)
        yield dict(
            deg=deg,
            level=level,
            h=h,
            axis=axes[i],
            column=j,
            max_abs=e[i, j],
            rms=np.mean(e**2) ** 0.5,
        )


if __name__ == "__main__":
    folder, lib, source, out = sys.argv[1:]
    save(Path(out), "virtual", list(run(Path(folder), lib, Path(source), verify=check)))
