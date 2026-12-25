"""Grasp matrix and static muscle recruitment. Forces are predictions, never applied."""

import copy
import json
import sys
from pathlib import Path

import clarabel as cl
import mujoco as mj
import numpy as np
import scipy.sparse as sp
from standing_cpu import torque_map
from wrist_dynamics import Exact, Wrist, control, model, run


def future(m, d, ids, cmd):
    a = d.act[m.actuator_actadr[ids]].copy()
    h = m.opt.timestep
    for _ in range(round(0.01 / h)):
        a += h * np.array(
            [
                mj.mju_muscleDynamics(x, v, m.actuator_dynprm[i, :3])
                for i, x, v in zip(ids, cmd, a)
            ]
        )
    return a


def inverse(m, d, ids, target):
    lo = np.zeros(len(ids))
    hi = np.ones(len(ids))
    for _ in range(16):
        mid = (lo + hi) * 0.5
        below = future(m, d, ids, mid) < target
        lo[below] = mid[below]
        hi[~below] = mid[~below]
    return (lo + hi) * 0.5


def grasp(m, d, P, preview=False, active=None):
    J = []
    for k, c in enumerate(d.contact):
        if active is not None and not active[k]:
            continue
        bodies = m.geom_bodyid[c.geom]
        if 0 in bodies or (not preview and c.dist > 1e-8):
            continue
        L, R = np.empty((2, 3, m.nv))
        for body, x in zip(bodies, [L, R]):
            mj.mj_jac(m, d, x, None, c.pos, int(body))
        J.append(
            (
                np.r_[
                    1.0,
                    c.friction[:2],
                ][:, None]
                * c.frame.reshape(3, 3)
            )
            @ (R - L)
            @ P
        )
    return np.vstack(J).T if J else np.zeros((P.shape[1], 0))


def recruit(m, d, chart, mode, kg, tie=False):
    w = copy.copy(d)
    w.qvel[:] = 0
    mj.mj_forward(m, w)
    passive, gain = torque_map(m, w)
    H = chart.P.T @ gain
    ids = np.flatnonzero(np.any(H[1:23] != 0.0, axis=0))
    if np.any(m.actuator_actadr[ids] < 0):
        raise ValueError("not a muscle")
    A = H[1:23, ids]
    active = None
    if mode == "predict":
        from floor_grip import lift, rigid

        scratch = copy.copy(d)
        shadow = copy.copy(chart)
        for key in ("speed", "q", "P", "curvature"):
            setattr(shadow, key, getattr(chart, key).copy())
        h = m.opt.timestep
        t = round(d.time, 6)
        vel = (lift(t + h) - lift(t)) / h
        acc = (vel - scratch.qvel[0]) / h
        scratch.qvel[0] = vel
        forces = rigid(m, scratch, acc, shadow)
        np.testing.assert_array_equal(w.contact.geom, d.contact.geom)
        active = [c.frame[:3] @ F > 1e-6 for c, F in zip(d.contact, forces)]
    G = grasp(m, w, chart.P, mode in ("preview", "predict"), active)
    target = chart.P.T @ (w.qfrc_bias - w.qfrc_passive - passive)
    if not np.any(G[-6:]):
        return dict(status="no_contact"), ids, None
    n = len(ids)
    nc = G.shape[1] // 3
    k = n + 3 * nc + 22
    eye = np.eye(k)
    muscles = eye[:n]
    contacts = eye[n : n + 3 * nc]
    residual = eye[-22:]
    rhs = target[1:].copy()
    rhs[-4] = kg * 9.81
    E = G[1:] @ contacts
    E[:22] += A @ muscles - residual
    lo = np.zeros(n)
    hi = np.ones(n)
    if mode in ("reachable", "predict"):
        lo, hi = future(m, d, ids, lo), future(m, d, ids, hi)
    if mode == "tied" or tie:
        # The four long flexors of each family receive a common activation.
        for family in ("FDP", "FDS"):
            group = [
                j for j, i in enumerate(ids) if m.actuator(i).name.startswith(family)
            ]
            E = np.vstack([E, muscles[group[1:]] - muscles[group[0]]])
            rhs = np.r_[rhs, np.zeros(len(group) - 1)]
    cfg = cl.DefaultSettings()
    cfg.verbose = False

    def solve(exact):
        eq = np.vstack([E, residual]) if exact else E
        b = np.r_[rhs, np.zeros(22)] if exact else rhs
        B = np.vstack([eq, muscles, -muscles, -contacts])
        # Exact static optimization first. If impossible report least joint-moment shortfall.
        cost = muscles if exact else residual
        result = cl.DefaultSolver(
            sp.csc_matrix(cost.T @ cost),
            np.zeros(k),
            sp.csc_matrix(B),
            np.r_[b, hi, -lo, np.zeros(3 * nc)],
            [cl.ZeroConeT(len(b)), cl.NonnegativeConeT(2 * n)]
            + [cl.SecondOrderConeT(3) for _ in range(nc)],
            cfg,
        ).solve()
        if str(result.status) not in ("Solved", "AlmostSolved"):
            return None
        x = np.array(result.x)
        if max(abs(eq @ x - b)) > 1e-5:
            return None
        if np.max(x[:n] - hi) > 1e-6 or np.max(lo - x[:n]) > 1e-6:
            return None
        forces = (contacts @ x).reshape(-1, 3)
        if max(np.linalg.norm(forces[:, 1:], axis=1) - forces[:, 0]) > 1e-5:
            return None
        return x

    x = solve(True)
    status = "balanced"
    if x is None:
        x = solve(False)
        status = "joint_deficit"
    if x is None:
        return dict(status="no_solution"), ids, None
    r = x[-22:]
    return (
        dict(
            status=status,
            n=n,
            deficit_Nm=np.linalg.norm(r),
            worst=m.joint(
                int(np.flatnonzero(chart.P[:, 1 + int(np.argmax(abs(r)))])[0])
            ).name,
            normal_N=sum(x[n : n + 3 * nc : 3]),
            peak_activation=max(x[:n]),
            commands={m.actuator(i).name: v for i, v in zip(ids, x[:n])},
        ),
        ids,
        x[:n],
    )


def test(
    ex,
    s,
    kg,
    ms,
    closed=False,
    predict=False,
    *,
    release=False,
    estimated=None,
    record=None,
    fixture=None,
    observer=None,
    tie=False,
):
    if fixture is None:
        chart = Wrist(ex, s)
        m = model(s, kg, wrist=True, chart=chart)
    else:
        m, chart = fixture
    old = control(m, s, chart)
    log = []
    init = None

    def feedback(m, d):
        nonlocal init
        if init is None:
            init = d.ctrl.copy()
        t = round(1000 * d.time)
        if release and t >= 2000:
            return
        if not closed:
            old(m, d)
        if t < 250 or (not closed and t % 50):
            if closed:
                old(m, d)
            return
        modes = (
            ["predict" if predict else "reachable"]
            if closed
            else ["tied", "independent", "reachable", "preview"]
        )
        for mode in modes:
            r, ids, a = recruit(
                m, d, chart, mode, kg if estimated is None else estimated, tie
            )
            if closed:
                if a is not None:
                    d.ctrl[ids] = inverse(m, d, ids, a)
                else:
                    d.ctrl[:] = init
                    old(m, d)
            contacts = [c.dist * 1000 for c in d.contact if m.geom("rod").id in c.geom]
            log.append(
                dict(
                    t=t,
                    mode=mode,
                    touch=sum(x <= 1e-5 for x in contacts),
                    near=len(contacts),
                    max_gap_mm=max(contacts, default=0),
                    **r,
                )
            )

    row = run(
        m,
        s,
        ms,
        chart=chart,
        feedback=feedback,
        swept=True,
        record=record,
        wrench_observer=observer,
        release=release,
        duration_ms=3000 if release else 2000,
        release_ms=2000,
    )
    return dict(
        kg=kg, closed=closed, log=log, release=release, estimated=estimated, **row
    )


if __name__ == "__main__":
    ex = Exact(Path(sys.argv[1]))
    if "stress" in sys.argv:
        for kg, estimated, release in [
            (10, None, True),
            (10, 5, False),
            (15, None, False),
        ]:
            print(
                json.dumps(
                    test(
                        ex,
                        sys.argv[2],
                        kg,
                        1,
                        True,
                        True,
                        release=release,
                        estimated=estimated,
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
        sys.exit()
    if "predict" in sys.argv:
        for ms in (1, 2, 0.5):
            for kg in [5, 10]:
                print(
                    json.dumps(
                        test(ex, sys.argv[2], kg, ms, True, True), allow_nan=False
                    ),
                    flush=True,
                )
        sys.exit()
    for closed in [False, True]:
        for ms in [1, 2, 0.5] if closed else [1]:
            for kg in [5, 10]:
                print(
                    json.dumps(test(ex, sys.argv[2], kg, ms, closed), allow_nan=False),
                    flush=True,
                )
