"""One rigid shoe/foot? Hold out the forefoot and navicular on development trials."""

from pathlib import Path
import sys
from ground_c3d import c3d
import numpy as np
from d0_ground import SOURCES, read, split, Rotation, save
from d0_rigid import align


def predict(X, Y):
    origin = X.mean(1, keepdims=True)
    R, e = align(X - origin)
    rest = (Y - origin)[:50].mean(0)
    return origin + rest @ R.transpose(0, 2, 1), R, e


def run(root):
    for key in SOURCES:
        path = root / key.rsplit("_squat_", 1)[0] / (key + ".c3d")
        p, *_ = read(path)
        c = c3d(path)
        names = [
            s.strip().removeprefix("QTMMod_")
            for s in c["parameters"]["POINT"]["LABELS"]["value"]
        ]
        for side in "lr":
            ids = [
                names.index(side + "_foot_" + s)
                for s in ("heel", "lat", "med", "m1", "m2", "m5", "navi")
            ]
            X = c["data"]["points"][:3, ids].T / 1000
            if (
                not np.isfinite(X).all()
                or np.any(np.all(X == 0, 2))
                or np.any(c["data"]["meta_points"]["residuals"][0, ids] < 0)
            ):
                raise ValueError("dropout")
            rear, fore = X[:, :3], X[:, 3:6]
            pred, R, e = predict(rear, X[:, 3:])
            rev, F, f = predict(fore, rear)
            front_err = np.linalg.norm(pred[:, :3] - fore, axis=2) * 1000
            back_err = np.linalg.norm(rev - rear, axis=2) * 1000
            nav = (X[:, 6] - pred[:, 3]) * 1000
            relative = np.degrees(
                Rotation.from_matrix(R.transpose(0, 2, 1) @ F).magnitude()
            )
            delta = np.linalg.norm(X[:, 0] - X[:, 4], axis=1) * 1000
            delta -= delta[:50].mean()
            for rep, (lo, k, hi) in enumerate(split(p), 1):
                sl = slice(lo, hi + 1)
                yield dict(
                    subject=key[:4],
                    side=side,
                    rep=rep,
                    rest_fore_p95_mm=np.percentile(front_err[:50], 95),
                    fore_p95_mm=np.percentile(front_err[sl], 95),
                    rear_p95_mm=np.percentile(back_err[sl], 95),
                    rear_fit_p95_mm=1000 * np.percentile(e[sl], 95),
                    fore_fit_p95_mm=1000 * np.percentile(f[sl], 95),
                    nav_z_bottom_mm=nav[k, 2],
                    relative_deg_p95=np.percentile(relative[sl], 95),
                    rest_relative_deg_p95=np.percentile(relative[:50], 95),
                    heel_m2_bottom_mm=delta[k],
                    peak_abs_heel_m2_mm=max(abs(delta[sl])),
                )


if __name__ == "__main__":
    save(Path(sys.argv[2]), "arch", list(run(Path(sys.argv[1]))))
