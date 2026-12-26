"""GroundLink development only: map plates geometrically, preserving analog samples."""

import sys
from pathlib import Path

import numpy as np
from ground_trial import SOURCES, split, trial
from scipy.spatial import ConvexHull


def margin(plate, xy):
    corners = np.asarray(plate["corners"]).T
    if (
        corners.shape != (4, 3)
        or np.any(corners[:, 2] != 0)
        or not np.isfinite(xy).all()
    ):
        raise ValueError("plate geometry")
    H = ConvexHull(corners[:, :2]).equations
    return float(-np.max(xy.reshape(-1, 2) @ H[:, :2].T + H[:, 2]))


def assign(plates, feet):
    result = []
    for foot in feet:
        hits = [i for i, p in enumerate(plates) if margin(p, foot) > 0]
        if len(hits) != 1:
            raise ValueError("straddling or ambiguous")
        result.extend(hits)
    if len(result) != 2 or len(set(result)) != 2:
        raise ValueError("shared plate")
    return result


def verify(p, n):
    if [p["unit_position"], p["unit_moment"], p["unit_force"]] != ["mm", "Nmm", "N"]:
        raise ValueError("units")
    F, M, C, T = [p[k].T for k in ("force", "moment", "center_of_pressure", "Tz")]
    if any(
        v.shape != (8 * n, 3) or not np.isfinite(v).all() for v in (F, M, C, T)
    ) or np.any(F[:, 2] <= 0):
        raise ValueError("unloaded or incomplete")
    o = p["corners"].mean(axis=1)
    err = np.max(abs(np.cross(C - o, F) + T - M))
    if err > 1e-5 or margin(p, C[:, :2]) < 0:
        raise ValueError(("moment or COP", err))
    return err


def paired(path, *, whole=False):
    return from_trial(trial(path, whole=whole))


def from_trial(data):
    points, force, start, _, c, frame, origin = data
    raw = c["data"]["points"][:3].T
    labels = [
        s.strip().removeprefix("QTMMod_")
        for s in c["parameters"]["POINT"]["LABELS"]["value"]
    ]
    groups = []
    for side in "lr":
        ix = [
            labels.index(side + "_foot_" + s)
            for s in ("heel", "lat", "m5", "m2", "toe", "m1", "med", "navi")
        ]
        if np.any(c["data"]["meta_points"]["residuals"][0, ix] < 0) or np.any(
            np.all(raw[:, ix] == 0, axis=2)
        ):
            raise ValueError("dropout")
        groups.append(raw[:, ix, :2])
    plates = c["data"]["platform"]
    indices = assign(plates, groups)
    if set(indices) != {0, 1}:
        raise ValueError("different plates than aggregate")
    F = np.stack([plates[i]["force"][2] for i in indices], axis=1)
    np.testing.assert_allclose(
        F.sum(1).reshape(-1, 8).mean(1), force[:, 2], rtol=0, atol=1e-9
    )
    for i in indices:
        verify(plates[i], len(points))
    return points, start, frame, origin, indices, plates, groups, F


def audit(path):
    points, _, _, _, indices, plates, groups, F = paired(path)
    other = max(
        np.max(abs(p["force"][2])) for i, p in enumerate(plates) if i not in indices
    )
    for side, i, foot in zip("lr", indices, groups):
        p = plates[i]
        err = verify(p, len(points))
        for rep, (lo, k, hi) in enumerate(split(points), 1):
            # Half-open synchronized interval. Never average COP directly.
            start = 8 * lo
            stop = 8 * hi
            z = p["force"][2, start:stop]
            xy = p["center_of_pressure"][:2, start:stop].T
            avg = np.average(xy, axis=0, weights=z)
            start_xy = foot[lo, 0]
            yield {
                "trial": path.stem,
                "rep": rep,
                "side": side,
                "plate": i + 1,
                "marker_margin_mm": margin(p, foot),
                "cop_margin_mm": margin(p, xy),
                "moment_err_Nmm": err,
                "other_peak_N": other,
                "substeps": len(z),
                "min_N": z.min(),
                "peak_N": z.max(),
                "mean_N": z.mean(),
                "impulse_Ns": z.sum() / 2000,
                "share": z.sum() / F[start:stop].sum(),
                "cop_x_mm": avg[0],
                "cop_y_mm": avg[1],
                "heel_move_mm": np.linalg.norm(foot[lo:hi, 0] - start_xy, axis=1).max(),
            }


if __name__ == "__main__":
    from native_report import save

    rows = []
    for n in SOURCES:
        rows.extend(audit(Path(sys.argv[1]) / n.rsplit("_squat_", 1)[0] / (n + ".c3d")))
    save(Path(sys.argv[2]), "plates", rows)
