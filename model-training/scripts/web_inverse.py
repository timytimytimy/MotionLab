"""Offline inverse dynamics. No pose, ground force or torque goes to the learner."""

import argparse
from pathlib import Path

import clarabel as cl
import mujoco as mj
import numpy as np
import opensim as osim
from body_rollout import cone_step
from fiber_fixedpoint import stationary
from high_knee import check_model, model_id
from mechanics import arms
from rib_backward import DiscreteTrial
from squat_stance import Screen, rays


def recruit(G, target, prior):
    # Soft equilibrium with explicit residuals. Remaining columns are friction rays and signed equality reactions.
    n = len(prior)
    m = G.shape[1]
    k = len(target)
    eye = np.eye(m + k)
    equality = np.hstack([G, np.eye(k)])
    diag = np.r_[
        np.full(n, 0.05), np.full(m - n, 1e-8), np.full(6, 100.0), np.ones(k - 6)
    ]
    sol, _ = cone_step(
        np.diag(diag),
        np.r_[0.05 * prior, np.zeros(m + k - n)],
        np.vstack([-equality, eye[:m], -eye[:n]]),
        np.r_[target, np.zeros(m), np.ones(n)],
        [cl.ZeroConeT(k), cl.NonnegativeConeT(m + n)],
    )
    return np.clip(sol[:n], 0, 1), sol[n:m], sol[m:]


def advance(x, u, params, laws):
    a = x.copy()
    up, down, smooth = params.T
    if smooth.any():
        raise ValueError("activation smoothing")
    for _ in range(20):
        y = a[: len(up)]
        scale = 0.5 + 1.5 * y
        y += (
            0.0005
            * (u[: len(up)] - y)
            / np.where(u[: len(up)] > y, up * scale, down / scale)
        )
        for j, law in enumerate(laws, len(up)):
            a[j] = law.clampActivation(
                float(a[j] + 0.0005 * law.calcDerivative(float(a[j]), float(u[j])))
            )
    return a


def invert(x, goal, params, laws):
    low = np.zeros_like(x)
    high = np.ones_like(x)
    for _ in range(13):
        mid = (low + high) / 2
        below = advance(x, mid, params, laws) < goal
        low, high = np.where(below, mid, low), np.where(below, high, mid)
    u = (low + high) / 2
    return u, advance(x, u, params, laws)


def frame(s, q, v, a, prior):
    m, d, b = s.m, s.d, s.body
    drive = s.e.session.live.drive
    extra = drive.joint
    d.qpos[:] = q
    d.qvel[:] = v
    mj.mj_forward(m, d)
    d.qacc[:] = a
    tau = np.empty(m.nv)
    mj.mj_rne(m, d, 1, tau)
    P = np.eye(m.nv)[:, s.e.session.live.knee.keep]
    for _, j, k, l, fn in s.curves:
        P[j] = P[l] * fn.calcDerivative([0], osim.Vector(1, float(q[k])))
    contacts = []
    for c in d.contact:
        if m.geom("floor").id in c.geom:
            jac = np.empty((3, m.nv))
            mj.mj_jac(m, d, jac, None, c.pos, int(max(m.geom_bodyid[c.geom])))
            contacts.append((jac @ P).T @ rays(min(c.friction[:2])))
    if not contacts:
        raise ValueError("no foot contact")
    n_ground = sum(c.shape[1] for c in contacts)
    eq = d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY
    if eq.any():
        jac = np.empty((d.nefc, m.nv))
        if mj.mj_isSparse(m):
            mj.mju_sparse2dense(
                jac, d.efc_J, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind
            )
        else:
            jac[:] = d.efc_J.reshape(jac.shape)
        B = (jac[eq] @ P).T
        contacts.extend([B, -B])
    b.routes.apply(m, d)
    R = np.vstack([arms(m, d, P)[b.ids], extra.matrix(m, d) @ P]).T
    L = d.actuator_length[b.ids]
    lengths = d.ten_length[extra.ids]

    def force(x):
        f = np.empty(438)
        f[:416] = stationary(b.case, L, x[:416])[1]
        for ix, bank in extra.banks:
            f[416 + ix] = bank.forces(lengths[ix], x[416 + ix])[:, 0]
        return f

    floor = np.r_[np.zeros(416), np.full(22, 0.01)]
    lo, hi = force(floor), force(np.ones(438))
    required = P.T @ (tau - d.qfrc_passive)
    tissue = s.e.session.live.knee.tissue
    if tissue is not None:
        required -= P.T @ tissue.apply(m, d)
    J = np.hstack(contacts)
    frac, load, _ = recruit(
        np.column_stack((R * (hi - lo), J)),
        required - R @ lo,
        (prior - floor) / (1 - floor),
    )
    from trc_realize import invert as invert_force

    act, _ = invert_force(force, floor, np.ones(438), lo + frac * (hi - lo), lo, hi)
    residual = required - J @ load - R @ force(act)
    return (
        act,
        residual,
        required,
        J[:, :n_ground] @ load[:n_ground],
        J[:, n_ground:] @ load[n_ground:],
    )


def generate(s, path, out, stride):
    drive = s.e.session.live.drive
    if drive.base_indices + drive.indices != list(range(438)):
        raise ValueError("channel order")
    with np.load(path) as f:
        check_model(f)
        if (
            f["reset_allowed"]
            or f["bar_kg"]
            or f["dt"] != 0.01
            or str(f["provenance"]) != "synthetic-web-ik"
        ):
            raise ValueError("reference")
        q, v, a = (f[k] for k in ("qpos", "qvel", "qacc"))
        goal = int(f["goal_mm"])
        depth = 1000 * (f["com"][0, 2] - f["com"][:, 2])
        stance = str(f["target_stance"])
    # The native standing reset settles the chosen stance vertically. Translate
    # offline IK as one rigid path. No velocity, angle or live state is changed.
    dz = s.q0[2] - q[0, 2]
    if stance != "native" and abs(dz) < 0.001:
        q[:, 2] += dz
    np.testing.assert_allclose(
        s.q0, q[0], atol=1e-7, rtol=0, err_msg="mismatched reset"
    )
    grid = np.unique(np.r_[np.arange(0, len(q), stride), len(q) - 1])
    x = drive.history[0].copy()
    prior = x
    result = []
    for i in grid:
        row = frame(s, q[i], v[i], a[i], prior)
        prior = row[0]
        result.append(row)
    targets, residual, required, ground, equality = map(
        np.array, zip(*result, strict=True)
    )
    laws = [muscle.getActivationModel() for muscle, _ in drive.parts]
    from scipy.interpolate import PchipInterpolator

    seq = PchipInterpolator(grid, targets)(np.arange(1, len(q)))
    commands = []
    for target in np.vstack([seq, np.tile(seq[-1], (50, 1))]):
        u, x = invert(x, target, drive.base.params, laws)
        commands.append((u, x))
    u, act = map(np.array, zip(*commands, strict=True))
    np.savez(
        out / (path.stem + ".npz"),
        knee_model=model_id(),
        names=s.e.session.names,
        u=u,
        act=act,
        goal_mm=goal,
        stance=stance,
        depth=np.pad(depth[1:], (0, 50)),
        grid=grid,
        targets=targets,
        residual=residual,
        required=required,
        ground=ground,
        equality=equality,
        q0=q[0],
        alignment_z_m=dz,
        verified=False,
    )
    print(path.stem, len(u), np.max(abs(residual[:, 6:])), flush=True)


def main(a):
    a.out.mkdir(parents=True, exist_ok=True)
    from itertools import groupby

    from squat_distill import stance_pose

    def key(path):
        with np.load(path) as data:
            return str(data["target_stance"])

    for stance, files in groupby(sorted(a.files, key=key), key=key):
        solve_group(a, stance_pose(a.root, stance), files)


def solve_group(a, stance, files):
    e = DiscreteTrial(stance=stance, task="dip", posture="girdle", ms=0.5, horizon=300)
    e.enable_contact()
    e.reset(seed=7)
    try:
        with np.load(a.root / "squat/analysis.npz") as data:
            s = Screen(e, data)
        for path in files:
            generate(s, path, a.out, a.stride)
    finally:
        e.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--stride", type=int, default=10)
    main(parser.parse_args())
