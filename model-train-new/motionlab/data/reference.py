"""Offline movement targets and a force feasibility check for a full squat.

This module never controls a simulated body. Fit the actual standing feet and
mass distribution. The offline inverse also proposes muscle-search starting points.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse as sp
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from motionlab.body.physics import (
    coupled_pose,
    allocate,
    arms,
    basis,
    gains,
    independent,
    mj,
    model,
    retarget,
)


def support_shift(m, states):
    """Horizontal mean heel/toe translation in metres, using scratch data."""
    feet = [m.body(f"{b}_{s}").id for b in ("calcn", "toes") for s in "rl"]
    d = mj.MjData(m)

    def point(q):
        d.qpos[:] = q[: m.nq]
        mj.mj_kinematics(m, d)
        return d.xpos[feet, :2].mean(axis=0)

    return point(states[-1]) - point(states[0])


class Posture:
    def __init__(self, m, stand):
        self.m, self.d = m, mj.MjData(m)
        self.ids = independent(m)
        self.joints = m.jnt_qposadr[self.ids]
        self.feet = [
            m.body(f"{name}_{side}").id for name in ("calcn", "toes") for side in "rl"
        ]
        self.hips = [m.body(f"femur_{s}").id for s in "rl"]
        self.knees = [m.body(f"tibia_{s}").id for s in "rl"]
        self.rot0 = Rotation.from_quat(stand[[4, 5, 6, 3]])
        self.start = self.flat(stand)
        self.set(self.start)
        self.foot0 = self.d.xpos[self.feet].copy()
        self.orientation = self.d.xmat[self.feet].copy()
        self.origin = self.d.subtree_com[1].copy()

    def flat(self, q):
        return np.r_[
            q[:3],
            (Rotation.from_quat(q[[4, 5, 6, 3]]) * self.rot0.inv()).as_rotvec(),
            q[self.joints],
        ]

    def set(self, y):
        """Compute kinematics on a scratch model, including dependent coordinates."""
        d, m = self.d, self.m
        d.qpos[:3] = y[:3]
        d.qpos[3:7] = (Rotation.from_rotvec(y[3:6]) * self.rot0).as_quat()[[3, 0, 1, 2]]
        d.qpos[self.joints] = y[6:]
        coupled_pose(m, d)

    def measure(self):
        return (
            (self.origin - self.d.subtree_com[1]) * 1000,
            (self.d.xpos[self.feet] - self.foot0) * 1000,
            (self.d.xpos[self.hips, 2] - self.d.xpos[self.knees, 2]) * 1000,
        )

    def shape(self, raw, target, margin=2.0, count=17, reserve=19.0):
        """Fit a smooth path over movement extent. No prescribed limb angles."""
        lo, hi = self.m.jnt_range[self.ids].T
        guard = np.deg2rad(margin)
        lower = np.r_[np.full(6, -2.0), lo + guard]
        upper = np.r_[np.full(6, 2.0), hi - guard]
        if (lower >= upper).any():
            raise ValueError("Cannot use this much joint reserve")
        source = np.array([self.flat(q) for q in raw])
        for y in source:
            if not np.isfinite(y).all():
                raise ValueError("Invalid source posture")
        z = []
        for y in source:
            self.set(y)
            z.append(self.measure()[0][2])
        src = np.asarray(source[: np.argmax(z) + 1])
        extent = np.asarray(z[: len(src)])
        nodes = np.linspace(0.0, 1.0, count)
        hints = np.array(
            [src[np.argmin(abs(extent - e * extent.max()))] for e in nodes]
        )
        hints = hints - hints[0] + self.start
        # A soft motion prior, promoting neutral spine and a relaxed upper body.
        reg = np.r_[np.ones(6), [7, 5, 5], np.full(14, 1.2), np.ones(14)]

        def loss(y, hint, fraction):
            self.set(y)
            com, foot, height = self.measure()
            return np.r_[
                foot.ravel() * 3,
                (self.d.xmat[self.feet] - self.orientation).ravel() * 180,
                com[:2] * 0.04,
                np.maximum(abs(com[:2]) - reserve, 0),
                com[2] - target * fraction,
                np.maximum(height + 6.0, 0)
                if fraction == 1.0 and target >= 400
                else np.zeros(2),
                (y - hint) * reg,
            ]

        # Propagate the extra flexion across the path as a prior to avoid
        # sharp changes in velocity due to a joint bound near the bottom.
        def solve(x, hint, t):
            r = least_squares(
                loss,
                x.clip(lower, upper),
                bounds=(lower, upper),
                args=(hint, t),
                ftol=3e-7,
                gtol=1.0e-6,
                max_nfev=60,
            )
            return r.x

        bottom = solve(hints[-1], hints[-1], 1.0)
        seed = hints + nodes[:, None] * (bottom - hints[-1])
        # Use a single smooth path towards that bottom for all intermediate IK.
        seed = 0.35 * seed + 0.65 * (
            (1 - nodes[:, None]) * self.start + nodes[:, None] * bottom
        )
        points = [self.start]
        for t, hint in zip(nodes[1:-1], seed[1:-1], strict=True):
            points.append(solve(hint, hint, t))
        points.append(bottom)
        return CubicSpline(nodes, points)


def smooth_path(body, q, target, total=200, lim=2.0, count=25, reserve=19.0):
    """Sparse joint fit of the entire descent, then symmetric return.

    The end poses stay fixed. Position and foot orientation residuals use
    analytical MuJoCo Jacobians including coupled coordinates. Penalize
    the acceleration and its changes so independent IK nodes cannot jerk
    the torso. These computations are offline and never write a rollout.
    """
    m, d = body.m, body.d
    n = len(body.start)
    t = np.linspace(0, 1, count + 1)
    v0 = np.stack([body.flat(r) for r in q])
    V = CubicSpline(np.linspace(0, 1, len(q)), v0)(t)
    base = V.copy()
    lo, hi = m.jnt_range[body.ids].T
    dt = total * 0.005 / count
    I = np.eye(count + 1)
    L = np.diff(np.vstack((I[1], I, I[-2])), n=2, axis=0) / dt**2
    # Mirror near bottom; smooth start.
    weights = np.r_[
        np.ones(3) * 9.0, [2.4, 2, 2], [2.6, 2.0, 2.0], np.ones(14), np.ones(14)
    ]
    D2 = sp.kron(L, sp.diags(weights / 6), format="csr")
    G = np.vstack((np.diff(L, axis=0) * 1.8, L[0] * 2.5))
    D3 = sp.kron(G, sp.diags(weights / 6), format="csr")
    for _ in range(9):
        losses = []
        mats = []
        for k, y in enumerate(V):
            body.set(y)
            B = basis(m, d)
            R = Rotation.from_rotvec(y[3:6])
            v = R.as_rotvec()
            theta = np.linalg.norm(v)
            if theta > 1e-8:
                w = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
                W = (
                    np.eye(3)
                    - (1 - np.cos(theta)) / theta**2 * w
                    + (theta - np.sin(theta)) / theta**3 * w @ w
                )
            else:
                W = np.eye(3)
            B[3:6, 3:6] = body.rot0.as_matrix().T @ W
            res = []
            jac = []

            def add(x, A, res=res, jac=jac):
                res.append(x)
                jac.append(A)

            com, foot, _height = body.measure()
            for i, b in enumerate(body.feet):
                j1 = np.empty((3, m.nv))
                j2 = np.empty((3, m.nv))
                mj.mj_jacBody(m, d, j1, j2, b)
                add(foot[i], 1000 * j1 @ B)
                delta = d.xmat[b].reshape(3, 3) @ body.orientation[i].reshape(3, 3).T
                add(100 * Rotation.from_matrix(delta).as_rotvec(), 100 * j2 @ B)
            j1 = np.empty((3, m.nv))
            mj.mj_jacSubtreeCom(m, d, j1, 1)
            scale = np.array([0.072, 0.2, 0.055])
            want = np.array([reserve, 0.0, target]) * (1 - np.cos(np.pi * t[k])) / 2
            add((com - want) * scale, -scale[:, None] * 1000 * j1 @ B)
            scale = np.where(abs(com[:2]) > 22.0, 0.8, 0.0)
            add(
                (com[:2] - com[:2].clip(-22, 22)) * scale,
                -scale[:, None] * 1000 * j1[:2] @ B,
            )
            sig = np.r_[
                np.ones(3) * 5, np.full(3, 2.0), [4, 3, 3], np.ones(14), np.ones(14) * 2
            ]
            add((y - base[k]) * sig, np.diag(sig))
            safe = y[6:].clip(lo + np.deg2rad(lim), hi - np.deg2rad(lim))
            add((y[6:] - safe) * 140, np.diag((y[6:] != safe) * 140.0) @ np.eye(n)[6:])
            losses.append(np.hstack(res))
            mats.append(sp.csr_matrix(np.vstack(jac)))
        r = np.concatenate([*losses, D2 @ V.ravel(), D3 @ V.ravel()])
        J = sp.vstack([sp.block_diag(mats), D2, D3], format="csc")[:, n:-n]
        step = spsolve(J.T @ J + sp.eye(J.shape[1]) * 0.1, -J.T @ r)
        V[1:-1] += step.reshape(count - 1, n)

    return CubicSpline(t, V, bc_type="clamped")


def portion(body, path, goal, phase):
    """Follow a shorter part of the same offline kinematic path and turn smoothly."""
    from scipy.optimize import brentq

    with np.load(path, allow_pickle=False) as f:
        count = int(f["duration"]) // 2
        poses = f["qpos"][: count + 1]
        if np.max(abs(body.flat(poses[0]) - body.start)) > 1e-8:
            raise ValueError("Source path has a different standing posture")
        if goal >= float(f["goal"]):
            raise ValueError("A portion must be shallower than its source")
    grid = np.linspace(0.0, 1.0, len(poses))
    spline = CubicSpline(
        grid, np.stack([body.flat(q) for q in poses]), bc_type="clamped"
    )

    def residual(value):
        body.set(spline(value))
        return body.measure()[0][2] - goal - 2.5

    cutoff = brentq(residual, 0.0, 1.0)
    # Map a complete down-up excursion to a shorter one while making
    # the path velocity continuous at the new turning point.
    return spline(
        2 / np.pi * np.arcsin(np.sin(np.pi * phase / 2) * np.sin(np.pi * cutoff / 2))
    )


def make_reference(
    m,
    stand,
    folder,
    goal=400.0,
    duration=200,
    margin=2.0,
    smooth=False,
    reserve=19.0,
    source=None,
    width=0.31,
):
    if not 0 < goal <= 450 or not 140 <= duration <= 210 or duration % 2:
        raise ValueError("Use a full movement within the evaluation horizon")
    key = Posture(m, stand)
    phase = np.minimum(np.arange(262) * 2.0 / duration, 2.0)
    a = np.minimum(phase, 2.0 - phase)
    if source is not None:
        if smooth:
            raise ValueError("Use either a pre-smoothed source or a new joint fit")
        path = portion(key, source, goal, a)
    else:
        raw = retarget(m, folder, 320, width=width)["qpos"]
        spline = key.shape(raw, goal + 2.5, margin, reserve=reserve)
        # Smooth turn-around, zero initial and final velocity and acceleration.
        progress = a**3 * (10 + a * (-15 + 6 * a))
        if smooth:
            raw = []
            for y in spline(progress[: duration // 2 + 1]):
                key.set(y)
                raw.append(key.d.qpos.copy())
            spline = smooth_path(
                key, raw, goal + 2.5, duration, margin, reserve=reserve
            )
            progress = a
        path = spline(progress)
    rows = []
    for y in path:
        key.set(y)
        com, foot, height = key.measure()
        rows.append((key.d.qpos.copy(), com, foot, height))
    q, com, foot, height = map(np.array, zip(*rows, strict=True))
    v = np.zeros((len(q), m.nv))
    for i in range(1, len(v) - 1):
        mj.mj_differentiatePos(m, v[i], 0.02, q[i - 1], q[i + 1])
    acc = np.gradient(v, 0.01, axis=0)
    return {
        "qpos": q,
        "velocity": v,
        "acceleration": acc,
        "metrics": com,
        "feet": foot,
        "height": height,
        "goal": goal,
        "margin": margin,
        "duration": duration,
    }


def feasibility(m, q, v, acc, *, prior=None, shear=False, coordinate_scale=None):
    """Inverse bound. Contact cone rays are free here, unlike actual simulation."""
    d = mj.MjData(m)
    d.qpos[:] = q
    d.qvel[:] = v
    mj.mj_forward(m, d)
    mat = basis(m, d)
    if coordinate_scale is not None:
        scale = np.asarray(coordinate_scale)
        if scale.shape != (mat.shape[1],) or not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError("Invalid virtual displacement scale")
        mat = mat * scale
    drive = arms(m, d, mat).T * gains(m, d)
    need = np.zeros(m.nv)
    mj.mj_mulM(m, d, need, acc)
    target = mat.T @ (need + d.qfrc_bias - d.qfrc_passive - d.qfrc_actuator)
    cols = []
    tangents = []
    sides = []
    floor = m.geom("floor").id
    feet = [m.body(f"{b}_{s}").id for b in ("calcn", "toes") for s in "rl"]
    for c in d.contact:
        if floor not in c.geom:
            continue
        bid = m.geom_bodyid[c.geom[1] if c.geom[0] == floor else c.geom[0]]
        if bid not in feet:
            continue
        jac = np.empty((3, m.nv))
        mj.mj_jac(m, d, jac, None, c.pos, bid)
        f = min(c.friction[:2])
        rays = np.array([[f, -f, 0, 0], [0, 0, f, -f], [1.0, 1.0, 1.0, 1.0]])
        cols.extend((250 * mat.T @ jac.T @ rays).T)
        tangents.append(250 * rays[:2])
        sides.extend([feet.index(bid) % 2] * 4)
    A = np.column_stack([drive, *cols])
    base = np.zeros(A.shape[1])
    if prior is not None:
        base[: m.nu] = prior
    if shear and tangents:
        # A soft preference among competing inverse solutions. These forces
        # are not passed to simulation. MuJoCo computes the actual ground load.
        tangent = sp.block_diag(tangents).toarray()
        auxiliary = np.pad(tangent, ((0, 0), (m.nu, 0)))
        solution = allocate(
            np.vstack((A, 0.02 * auxiliary)),
            np.r_[target, np.zeros(len(auxiliary))],
            base,
        )
    else:
        solution = allocate(A, target, base)
    if prior is not None:
        # A proposal to be perturbed in muscle space, never applied to mjData.act.
        return solution[: m.nu]
    residual = A @ solution - target
    F = np.bincount(sides, weights=250 * solution[m.nu :], minlength=2)
    return {
        "root_force_N": np.linalg.norm(residual[:3]),
        "root_moment_Nm": np.linalg.norm(residual[3:6]),
        "joint_Nm": np.max(abs(residual[6:])),
        "foot_N": F,
        "peak_activation": solution[: m.nu].max(),
        "contacts": len(sides) // 4,
    }


def audit(m, ref, freq):
    q = ref["qpos"]
    ids = independent(m)
    lo, hi = m.jnt_range[ids].T
    z = q[:, m.jnt_qposadr[ids]]
    clearance = np.degrees(np.minimum(z - lo, hi - z))
    tg = np.argmax(ref["metrics"][:, 2])
    print(
        "deepest step",
        tg,
        "com",
        ref["metrics"][tg].round(3),
        "hip-knee",
        ref["height"][tg].round(3),
        "foot max",
        np.linalg.norm(ref["feet"], axis=2).max().round(3),
        "drift",
        abs(ref["metrics"][:, :2]).max().round(2),
        "clearance",
        clearance.min().round(3),
        flush=True,
    )
    print("peak angles", np.degrees(z[tg]).round(1), flush=True)
    steps = np.unique(np.r_[np.arange(0, ref["duration"] + 1, freq), tg])
    data = [
        feasibility(m, q[t], ref["velocity"][t], ref["acceleration"][t]) for t in steps
    ]
    out = {k: np.array([r[k] for r in data]) for k in data[0]}
    for name, item in out.items():
        print(
            name,
            "min",
            item.min().round(4),
            "max",
            item.max().round(4),
            "bottom",
            item[steps == tg].round(4),
            flush=True,
        )
    return dict(steps=steps, **out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stand", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--goal", type=float, default=400)
    p.add_argument("--duration", type=int, default=200)
    p.add_argument("--margin", type=float, default=2.0)
    p.add_argument("--reserve", type=float, default=19.0)
    p.add_argument("--smooth", action="store_true")
    p.add_argument("--source", type=Path)
    p.add_argument("--after", type=Path)
    p.add_argument("--freq", type=int, default=5)
    a = p.parse_args()
    m = model()
    context = {}
    if a.after:
        from motionlab.evaluation.replay import cycles

        if a.source or not a.smooth:
            p.error("Re-fit a full Web reference with --smooth")
        with np.load(a.after, allow_pickle=False) as f:
            prior = dict(f)
        reports = cycles(m, prior, a.goal)
        if not reports or not all(row["pass"] for row in reports):
            raise ValueError("The completed prefix must pass the original audit")
        shift = support_shift(m, prior["states"])
        # The Web path defines the rearward direction as negative x.
        a.reserve += 1000 * shift[0]
        if a.reserve <= 0:
            raise ValueError("No room for the original rearward motion")
        context = {
            "prefix_hash": hashlib.sha256(prior["u"].tobytes()).hexdigest(),
            "support_shift": shift,
            "rearward_room_mm": a.reserve,
        }
    with np.load(a.stand) as data:
        ref = make_reference(
            m,
            data["stand"],
            a.folder,
            a.goal,
            a.duration,
            a.margin,
            a.smooth,
            a.reserve,
            a.source,
        )
    print("reference only, no forward motion", flush=True)
    out = audit(m, ref, a.freq)
    np.savez_compressed(a.output, **ref, **out, **context)
