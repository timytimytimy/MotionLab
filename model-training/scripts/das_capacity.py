"""Independent range bound, virtual-work and local muscle tests for the pinned DAS3 XML."""

import sys
from pathlib import Path

import numpy as np
from das_source import INSERT, ORIGIN, Source, jac, save
from scipy.linalg import null_space
from scipy.optimize import linprog, lsq_linear
from scipy.spatial.transform import Rotation


def bracket(src, n=64):
    # Three AC rotations about a common point, lever norm upper-bounds every length derivative.
    lo, hi = src.bounds[:, 3:6]
    c = np.array([0.2077, -0.0001, 0.0282]) - ORIGIN

    def length(x):
        return np.linalg.norm(c + Rotation.from_euler("YZX", x).apply(INSERT), axis=-1)

    rng = np.random.default_rng(42)
    mismatch = []
    for z in rng.uniform(*src.bounds, (32, 9)):
        mismatch.append(abs(src.geometry(z)[-1] - length(z[3:6])))
    if max(mismatch) > 1e-10:
        raise ValueError("AC transform")
    axes = [a + (b - a) * (np.arange(n) + 0.5) / n for a, b in zip(lo, hi)]
    plane = np.array(np.meshgrid(*axes[1:])).reshape(2, -1).T
    best = np.inf
    for v in axes[0]:
        best = min(best, length(np.column_stack([np.full(len(plane), v), plane])).min())
    lower = best - np.linalg.norm(INSERT) * sum(hi - lo) / (2 * n)
    x = lower - 0.0174
    return dict(
        n=n,
        positions=n**3,
        max_FK_m=max(mismatch),
        lower_m=lower,
        upper_m=best,
        min_force_N=40000 * (x + np.hypot(x, 0.001)),
    )


def forces(src, q, level):
    src.put(q)
    for a in src.ms:
        a.setActivation(src.s, level)
    src.m.equilibrateMuscles(src.s)
    src.m.realizeDynamics(src.s)
    return np.array([a.getTendonForce(src.s) for a in src.ms])


def capacity(src):
    for i, q in src.cases():
        J = jac(src.sample, q, 1e-5)
        J2 = jac(src.sample, q, 5e-6)
        arms = -J[4:].T
        a, b = [forces(src, q, level) for level in (0.01, 1.0)]
        if not np.isfinite(np.r_[a, b, J.ravel()]).all():
            raise ValueError("nonfinite")
        low, high = np.minimum(a, b), np.maximum(a, b)
        active = arms * (high - low)
        load, _ = src.loads(q)
        f = jac(src.offsets(q), q, 1e-5)
        # Separate clavicle-only spin from motion visible on the scapula.
        N = null_space(f[:6], rcond=1e-7)
        _, sing, V = np.linalg.svd(f[6:12] @ N, full_matrices=False)
        if sum(sing > 1e-7) != 2:
            raise ValueError("blade")
        T = N @ V[:2].T
        M = T.T @ active
        directions = []
        for k in (0, 1):
            for sign in (-1, 1):
                lp = linprog(sign * M[k], A_eq=M[[1 - k]], b_eq=[0], bounds=(0, 1))
                if not lp.success:
                    raise RuntimeError(lp.message)
                directions.append(-lp.fun)
        for label, external in [
            ("none", np.zeros(9)),
            ("conoid", J[3] * load[2]),
            ("contact", J[1:3].T @ load[:2]),
            ("both", J[1:4].T @ load),
        ]:
            target = J[0] - external - arms @ low
            res = lsq_linear(
                active, target, bounds=(0, 1), method="bvls", max_iter=1000
            )
            if not res.success:
                raise RuntimeError(res.message)
            yield dict(
                case=i,
                mode=label,
                norm_Nm=np.linalg.norm(res.fun),
                passive_external_Nm=np.linalg.norm(external),
                min_increment_Nm=min(directions),
                negative_gains=int((b < a - 1e-7).sum()),
                fd_arm_mm=1000 * abs(J[4:] - J2[4:]).max(),
            )


if __name__ == "__main__":
    src = Source(Path(sys.argv[1]))
    dst = Path(sys.argv[2])
    save(dst, "bracket", [bracket(src, n) for n in (32, 64, 128)])
    save(dst, "capacity", list(capacity(src)))
