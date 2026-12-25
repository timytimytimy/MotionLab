"""Cross-validate static force interpolation. No live solver callbacks."""

import sys
from pathlib import Path

import numpy as np
from native_report import save
from normal_material import Normal
from probe_mp import fixture, reaction, reference
from scipy.interpolate import PchipInterpolator


def estimate(lengths, forces, x):
    if (
        np.ndim(lengths) != 1
        or np.shape(lengths) != np.shape(forces)
        or len(lengths) < 2
        or not np.isfinite(np.r_[lengths, forces, x]).all()
        or lengths[0] <= 0
        or forces[0] <= 0
        or not (np.diff(lengths) > 0).all()
        or not (np.diff(forces) > 0).all()
    ):
        raise ValueError("invalid calibration")
    if x < lengths[0] or x > lengths[-1]:
        return None
    return float(PchipInterpolator(lengths, forces, extrapolate=False)(x))


def install(m, k, law):
    tip = m.geom("tip").id
    body = m.body(f"{k}midph_r").id
    (pad,) = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
    diag = m.body_invweight0[body, 0] + m.body_invweight0[m.geom_bodyid[tip], 0]
    ref, imp = law.encode(diag)
    # Dedicated mocap probe only. Zero displacement measured from geometric tangency.
    m.geom_priority[tip] = m.geom_priority[pad] + 1
    m.geom_solimp[tip] = imp
    m.geom_solref[tip] = ref
    m.geom_margin[pad] = 0
    m.geom_margin[tip] = 0


def holdout(x, k, split):
    forces = np.arange(1.0, 7.0)
    for j, depth in enumerate(x[k]):
        if split == "digit":
            a = np.delete(x, k, axis=0).mean(axis=0)
            b = forces
        elif split == "level":
            a = np.delete(x[k], j)
            b = np.delete(forces, j)
        else:
            raise ValueError("split")
        yield depth, forces[j], estimate(a, b, depth), depth * (a @ b) / (a @ a)


def audit(x):
    for geo, rot, mode in [
        (False, True, "host"),
        (False, False, "no_rotor"),
        (True, True, "shape"),
        (True, False, "both"),
    ]:
        original = fixture(geo, rot)
        test = fixture(geo, rot)
        for k in range(4):
            for split in ("level", "digit"):
                rows = []
                for depth, target, pred, linear in holdout(x, k, split):
                    if pred is None:
                        continue
                    refs = []
                    baseline = reaction(
                        original,
                        k + 2,
                        depth,
                        observe=lambda d, i, refs=refs: refs.append(Normal.read(d, i)),
                    )
                    # Static samples do not identify rate or acceleration coefficients.
                    law = Normal(
                        pred * 1000 / depth, refs[0].damping, refs[0].inertance
                    )
                    install(test, k + 2, law)
                    observed = reaction(test, k + 2, depth, observe=law.verify)
                    np.testing.assert_allclose(observed, pred, atol=1e-6, rtol=0)
                    rows.append(
                        [
                            baseline - target,
                            linear - target,
                            observed - target,
                            observed - pred,
                        ]
                    )
                err = np.array(rows)
                if not rows:
                    raise ValueError("no overlap")
                rmse = np.sqrt(np.mean(err**2, axis=0))
                yield {
                    "mode": mode,
                    "digit": k + 2,
                    "holdout": split,
                    "tested": len(rows),
                    "outside": 6 - len(rows),
                    "stock_rmse_N": rmse[0],
                    "linear_rmse_N": rmse[1],
                    "curve_rmse_N": rmse[2],
                    "native_max_N": abs(err[:, 3]).max(),
                }


if __name__ == "__main__":
    save(Path(sys.argv[2]), "holdout", list(audit(reference(Path(sys.argv[1])))))
