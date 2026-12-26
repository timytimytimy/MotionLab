"""Local GroundLink squat. No tracking forces, replay data or geometry enter training."""

import os
from pathlib import Path

import mujoco as mj
import numpy as np
from d0_chart import Source, cluster, sample, solve, trunk
from ground_c3d import c3d
from ground_trial import split, unit
from plate_pair import paired
from scipy.ndimage import gaussian_filter1d
from squat_replay import external


def smooth(x, hz):
    return gaussian_filter1d(x, 0.04 * hz, axis=0)


def observations(file):
    points, start, frame, origin, indices, plates, _, _ = paired(file)
    c = c3d(file)
    labels = [
        n.strip().removeprefix("QTMMod_")
        for n in c["parameters"]["POINT"]["LABELS"]["value"]
    ]
    raw = c["data"]["points"][:3].T * 0.001

    def pair(s, k):
        ids = [labels.index(s + "_" + k + "_" + e) for e in ("lat", "med")]
        if (c["data"]["meta_points"]["residuals"][0, ids] < 0).any():
            raise ValueError(k)
        return raw[:, ids].mean(1)

    def marker(s, k):
        j = labels.index(s + "_" + k)
        if (c["data"]["meta_points"]["residuals"][0, j] < 0).any():
            raise ValueError(k)
        return raw[:, j]

    data = []
    for i in indices:
        force, moment = external(
            plates[i], frame, origin, np.zeros((len(points), 1, 3))
        )
        data.append(np.c_[force, moment[:, 0]])
    w = np.stack(data, axis=1)
    directions = []
    for s in "lr":
        shoulder = (marker(s, "sho_ant") + marker(s, "sho_post")) / 2
        directions.extend(
            [unit(pair(s, "elb") - shoulder), unit(pair(s, "wri") - pair(s, "elb"))]
        )
    return points, start, w, np.stack(directions, 1) @ frame.T


def reconstruct(r, file, out):
    points, start, w, dirs = observations(file)
    r.segment_only = True
    r.stance(points)
    target = r.targets(points)
    pelvis, thorax = cluster(file), trunk(file)
    template = thorax[:50].mean(0) @ r.basis
    neutral = pelvis[:50].mean(0)
    lo, bottom, hi = next(iter(split(points)))
    frames = np.arange(lo - 125, hi + 126, 2.5)
    poses = []
    x = r.x0.copy()
    for k in frames:
        r.torso_cluster = template, sample(thorax, k)
        x = solve(r, x, sample(target, k), neutral, sample(pelvis, k))
        poses.append(x.copy())
    take = slice(25, -25)
    X = smooth(np.array(poses), 100)
    W = smooth(np.array([sample(w, k) for k in frames]), 100)
    err = np.array([r.fk(x) - sample(target, k) for x, k in zip(X, frames)])
    np.savez(
        out / "ik.npz",
        pose=X,
        directions=smooth(np.array([sample(dirs, k) for k in frames]), 100),
        frames=frames + start,
        bottom=bottom + start,
        raw=w,
        first=start,
        wrench=W,
        error=err,
    )
    print(
        "IK",
        frames[take][[0, -1]],
        np.sqrt(np.mean(np.sum(err[take, :, :5] ** 2, axis=-1))),
        r.names,
        flush=True,
    )


def fit_arms(r, poses, directions):
    from scipy.optimize import least_squares

    m, d = r.m, r.d
    from exact_joints import Exact

    linked = Exact(Path(os.environ["TSM_DIR"])).m
    q = []
    error = []
    for s in "lr":
        names = [
            n + "_" + s
            for n in ("elv_angle", "shoulder_elv", "shoulder_rot", "elbow_flex")
        ]
        ix = [m.joint(n).qposadr[0] for n in names]
        limits = np.array([m.joint(n).range for n in names]).T
        pts = [
            m.joint(n + "_" + s).id for n in ("shoulder_elv", "elbow_flex", "flexion")
        ]
        # For offline IK only, use the donor scapular rhythm as a prior.
        # Re-evaluate all inverse rotations at each trial elevation.
        targets = []
        columns = []
        scales = []
        for k, parent in enumerate(linked.eq_obj2id):
            if parent < 0 or linked.joint(parent).name not in names[:2]:
                continue
            col = names.index(linked.joint(parent).name)
            child = m.joint(linked.joint(linked.eq_obj1id[k]).name)
            c = linked.eq_data[k, :5]
            if np.any(c[[0, 2, 3, 4]]) or c[1] == 0:
                raise ValueError("arm chart")
            targets.append(child.qposadr[0])
            columns.append(col)
            scales.append(c[1])
            lo, hi = np.sort(child.range / c[1])
            limits[:, col] = [max(lo, limits[0, col]), min(hi, limits[1, col])]

        def residual(
            a, goal, ix=ix, targets=targets, columns=columns, scales=scales, pts=pts
        ):
            d.qpos[ix] = a
            d.qpos[targets] = a[columns] * scales
            mj.mj_kinematics(m, d)
            return (unit(np.diff(d.xanchor[pts], axis=0)) - goal).ravel()

        a = np.array([1.3, 0.5, 0, 0.5])
        side = []
        err = []
        for x, goal in zip(
            poses, directions[:, 0:2] if s == "l" else directions[:, 2:]
        ):
            r.fk(x)
            sol = least_squares(
                lambda y, goal=goal, a=a: np.r_[residual(y, goal), 0.1 * (y - a)],
                a,
                bounds=limits,
                max_nfev=50,
            )
            a = sol.x
            err.append(residual(a, goal))
            side.append(d.qpos[ix + targets].copy())
        q.append((ix + targets, smooth(np.array(side), 100)))
        error.append(err)
    full = []
    for i, x in enumerate(poses):
        r.fk(x)
        for idx, seq in q:
            d.qpos[idx] = seq[i]
        full.append(d.qpos.copy())
    return np.array(full), np.array(error)


def recruitment(R, y, force):
    import clarabel as cl
    from scipy import sparse as sp
    from trc_realize import invert

    k, n = R.shape
    z = np.zeros(n)
    o = np.ones(n)
    lo = force(z)
    hi = force(o)
    # Signed moment slack in Nm. Penalize 1 Nm like one fully recruited channel.
    I = sp.eye(n)
    A = sp.bmat(
        [[sp.csc_matrix(R * (hi - lo)), sp.eye(k)], [-I, None], [I, None]], format="csc"
    )
    settings = cl.DefaultSettings()
    settings.verbose = False
    sol = cl.DefaultSolver(
        sp.eye(n + k, format="csc"),
        np.zeros(n + k),
        A,
        np.r_[y - R @ lo, z, o],
        [cl.ZeroConeT(k), cl.NonnegativeConeT(2 * n)],
        settings,
    ).solve()
    if str(sol.status) != "Solved":
        raise ValueError(sol.status)
    frac = np.array(sol.x[:n]).clip(0, 1)
    a, f = invert(force, z, o, lo + frac * (hi - lo), lo, hi)
    return a, f, lo


def cut_forces(m, d, ids, body, F):
    """Tendon pull on each distal subtree. Both ends of a wrap belong to its geom."""
    inside = np.zeros((m.nbody, len(body)))
    for i in range(1, m.nbody):
        inside[i] = inside[m.body_parentid[i]]
        if i in body:
            inside[i, body.index(i)] = 1
    out = np.zeros((len(body), 3))
    for t, f in zip(m.actuator_trnid[ids, 0], F):
        if f == 0:
            continue
        a = m.tendon_adr[t]
        b = d.ten_wrapadr[t]
        w = slice(a, a + m.tendon_num[t])
        path = slice(b, b + d.ten_wrapnum[t])
        geom = d.wrap_obj.ravel()[path]
        owners = m.geom_bodyid[geom].copy()
        owners[geom == -1] = m.site_bodyid[
            m.wrap_objid[w][m.wrap_type[w] == mj.mjtWrap.mjWRAP_SITE]
        ]
        sign = -np.diff(inside[owners], axis=0)
        if not sign.any():
            continue
        vec = np.diff(d.wrap_xpos.reshape(-1, 3)[path], axis=0)
        valid = sign.any(axis=1)
        out += (
            sign[valid].T
            @ (vec[valid] / np.linalg.norm(vec[valid], axis=1, keepdims=True))
            * f
        )
    return out


def analyse(r, folder, lib, out):
    from body_rollout import Body, arms
    from d0_pelvis import tangent

    b = Body(folder, lib, "chart")
    b.fiber_start = "static"
    m, d = r.m, r.d
    ids = [m.actuator(n).id for n in b.case.names]
    src = np.load(out / "ik.npz")
    X = src["pose"]
    W = src["wrench"]
    from lumbar_image import install_image
    from squat_body import physical_frames
    from trc_ranges import violations

    install_image(m, folder)
    Q, arm_error = fit_arms(r, X, src["directions"])
    print("arm rms", np.sqrt(np.mean(arm_error**2)), flush=True)
    for q in Q[25:-25]:
        bad = [v for v in violations(m, q) if max(v[2] - v[1], v[1] - v[3]) > 1e-6]
        if bad:
            raise ValueError(bad)
    dt = 0.01
    V = np.empty((len(Q) - 1, m.nv))
    for v, q0, q1 in zip(V, Q, Q[1:]):
        mj.mj_differentiatePos(m, v, dt, q0, q1)
    V = np.vstack([V[0], (V[1:] + V[:-1]) / 2, V[-1]])
    A = np.gradient(V, dt, axis=0)
    joints = ["lumbar5"] + [
        k + "_" + s for s in "lr" for k in ("femur", "tibia", "talus")
    ]
    body = [m.body(n).id for n in joints]

    def inverse(q, v, a, w):
        d.qpos[:] = q
        d.qvel[:] = v
        mj.mj_forward(m, d)
        d.qacc[:] = a
        tau = np.empty(m.nv)
        mj.mj_rne(m, d, 1, tau)
        ext = np.zeros_like(tau)
        for side, p in zip("lr", w):
            mj.mj_applyFT(
                m, d, p[:3], p[3:], np.zeros(3), m.body("calcn_" + side).id, ext
            )
        return tau - ext

    original = np.array([inverse(*vals) for vals in zip(Q, V, A, W)])
    physical_frames(m)
    data = []
    for i, (x, q, v, a, w) in enumerate(zip(X, Q, V, A, W)):
        required = inverse(q, v, a, w)
        P = tangent(r, x)[:, 6:]
        y = P.T @ required
        b.routes.apply(m, d)
        L = d.actuator_length[ids].copy()
        R = arms(m, d, P)[ids].T
        act, F, passive = recruitment(R, y, lambda u, L=L: b.equilibrate(L, u)[1])
        C = R * F
        data.append(
            {
                "net": y,
                "contribution": C,
                "activation": act,
                "force": F,
                "passive": passive,
                "residual": y - C.sum(1),
                "root": required[:6],
                "legacy_root": original[i, :6],
                "legacy_net": P.T @ original[i],
                "pull": cut_forces(m, d, ids, body, F),
                "com": d.subtree_com[1].copy(),
                "centers": d.subtree_com[body].copy(),
            }
        )
        if i % 50 == 0:
            print("ID", i, abs(y - C.sum(1)).max(), flush=True)
    result = {k: np.array([it[k] for it in data]) for k in data[0]}
    acc = np.gradient(np.gradient(result.pop("centers"), dt, axis=0), dt, axis=0)
    reaction = (acc - m.opt.gravity) * m.body_subtreemass[body, None]
    reaction[:, 1:4] -= W[:, 0, None, :3]
    reaction[:, 4:] -= W[:, 1, None, :3]
    result.update(
        intersegment=reaction,
        reaction=reaction - result["pull"],
        qpos=Q,
        wrench=W,
        pose=X,
        frame=src["frames"],
        error=src["error"],
    )
    take = slice(25, -25)
    independent = (
        np.gradient(np.gradient(result["com"], dt, axis=0), dt, axis=0) - m.opt.gravity
    ) * m.body_subtreemass[1] - W[:, :, :3].sum(axis=1)
    print(
        "COM vs RNE RMS N",
        np.sqrt(np.mean((independent[take] - result["root"][take, :3]) ** 2, axis=0)),
    )
    if not all(np.isfinite(a).all() for a in result.values()):
        raise ValueError("nonfinite inverse dynamics")
    np.savez_compressed(
        out / "analysis.npz",
        **{k: v[take] for k, v in result.items()},
        muscles=b.case.names,
        axes=r.names,
        joints=joints,
        mass=m.body_subtreemass[1],
        dt=dt,
    )
    for k in ("legacy_root", "root", "residual", "legacy_net", "net"):
        print(k, "rms", np.sqrt(np.mean(result[k][take] ** 2, axis=0)).round(2))


if __name__ == "__main__":
    import sys

    folder = Path(os.environ["TSM_DIR"])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    r = Source(folder)
    reconstruct(r, Path(sys.argv[1]), out)
    analyse(r, folder, Path(os.environ["DN_PROBE"]), out)
