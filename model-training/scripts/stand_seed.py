"""Reconstruct the synthetic guarded reset candidates. No dynamics or model edits."""

import mujoco as mj
import numpy as np
from body_rollout import arms
from body_variant import AC, GH, SC
from joint_start import solve
from scipy.optimize import minimize
from squat_env import SquatEnv
from stand_balance import GIRDLE_SEED, THUMB, THUMB_SEED, Gap


def derive(e):
    b, ex, ini, *_ = e.session.cache["reset"]
    j = e.session.live.joint
    m = e.m
    d = mj.MjData(m)
    d.qpos[:] = ini.qpos
    q = {n: float(d.joint(n).qpos[0]) for n in ex.names}
    gap = Gap(m)
    g0 = np.asarray(gap(ini.qpos))

    def candidate(keys, x):
        return q | {
            name + "_" + s: v for name, v in zip(keys, x, strict=True) for s in "lr"
        }

    def residual(x, hand=False):
        keys = THUMB if hand else SC + AC
        axes = (
            keys
            if hand
            else keys + GH + ("elbow_flex", "pro_sup", "deviation", "flexion")
        )
        rows = [ex.names.index(n + "_l") for n in axes]
        B = ex.forward(d, candidate(keys, x))
        b.routes.apply(m, d)
        L = d.actuator_length[b.ids].copy()
        A = arms(m, d, B)[b.ids]
        if not hand:
            A = np.vstack([A, j.matrix(m, d) @ B])
        A = A.T[rows]
        y = B[:, rows].T @ (d.qfrc_bias - d.qfrc_passive)
        ids = np.flatnonzero(np.any(abs(A) > (1e-10 if hand else 1e-9), axis=0))

        def forces(z):
            base = b.equilibrate(L, np.full(416, z))[1]
            if hand:
                return base[ids]
            extra = np.zeros(len(j.ids))
            for ix, bank in j.banks:
                if any(416 + i in ids for i in ix):
                    extra[ix] = bank.forces(
                        d.ten_length[np.array(j.ids)[ix]], z or 0.01
                    )[:, 0]
            return np.r_[base, extra][ids]

        _, _, err, _, _ = solve(A[:, ids], forces(0.0), forces(1.0), y)
        return err @ err

    bounds = np.array([m.joint(k + "_l").range for k in SC + AC])
    span = np.ptp(bounds, axis=1)
    x = np.array([q[k + "_l"] for k in SC + AC])
    t = (x - bounds[:, 0]) / span
    margin = np.minimum(t, 1 - t)

    def angles(u):
        return bounds[:, 0] + u * span

    def cond(u):
        ex.forward(d, candidate(SC + AC, angles(u)))
        return np.array(gap(d.qpos)) - g0

    r = minimize(
        lambda u: residual(angles(u)),
        t,
        method="SLSQP",
        bounds=list(zip(margin, 1 - margin, strict=True)),
        constraints=[{"type": "ineq", "fun": cond}],
        options={"maxiter": 28, "ftol": 1e-10, "eps": 1e-6},
    )
    print(
        "SC+AC radians",
        angles(r.x),
        "left Nm",
        np.sqrt(residual(x)),
        np.sqrt(r.fun),
        "gap mm",
        g0,
        g0 + cond(r.x),
    )
    if not r.success or np.any(cond(r.x) < -1e-8) or r.fun > 1e-10:
        raise RuntimeError(r)
    # Optimization need not give a unique posture. Also check the pinned choice.
    pin = (GIRDLE_SEED - bounds[:, 0]) / span
    if (
        np.any(cond(pin) < 0)
        or np.any(np.minimum(pin, 1 - pin) < margin - 1e-10)
        or residual(GIRDLE_SEED) > 1e-10
    ):
        raise RuntimeError("girdle pin")
    q = candidate(SC + AC, GIRDLE_SEED)
    bounds = np.array([m.joint(k + "_l").range for k in THUMB])
    span = np.ptp(bounds, axis=1)
    r = minimize(
        lambda u: residual(u * span, True),
        np.zeros(4),
        bounds=bounds / span[:, None],
        method="L-BFGS-B",
        options={"eps": 1e-6, "ftol": 1e-14, "gtol": 1e-10},
    )
    print(
        "thumb radians",
        r.x * span,
        "left Nm",
        np.sqrt(residual(np.zeros(4), True)),
        np.sqrt(r.fun),
    )
    if not r.success or abs(residual(THUMB_SEED, True) - r.fun) > 1e-8:
        raise RuntimeError(r)


if __name__ == "__main__":
    env = SquatEnv()
    try:
        env.reset(seed=7)
        derive(env)
    finally:
        env.close()
