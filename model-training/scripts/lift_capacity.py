"""Static bar transfer, no support from lift-off blocks or joint stops."""

import mujoco as mj
import numpy as np
import opensim as os
from lift_probe import reset
from trc_effort import effort
from trc_points import pads
from trc_realize import invert
from trc_rig import arms, source_pose
from trc_static_bar import back_sites, columns, cone
from trc_whole_load import whole


def prepare(r, sp, v, q, *, palms=False):
    m, d = r.m, r.d
    reset(r, v, q, palms=palms)
    B = r.ex.forward(d, source_pose(r.ex, r.idx, q))
    np.testing.assert_allclose(d.qpos, q, atol=1e-10, rtol=0)
    for _, bank in r.extra.banks:
        bank.state = os.State(bank.clean_state)
    r.b.routes.apply(m, d)
    r.L = d.actuator_length[r.b.ids].copy()
    r.extraL = d.ten_length[r.extra.ids].copy()
    r.P = P = np.column_stack([np.eye(m.nv)[:, :6], B])

    def fn(u):
        return r.force(u, lambda act: sp.start(d, act))

    r.low = fn(r.start)
    r.high = fn(r.end)
    R = np.array([[a.computeMomentArm(sp.s, c) for a in sp.muscles] for c in sp.cs])
    r.C = np.column_stack(
        [
            arms(m, d, P)[r.ids].T,
            (r.extra.matrix(m, d) @ P).T,
            P[sp.idx].T @ R,
            (r.thumb.matrix(m, d) @ P).T,
        ]
    )
    r.rhs = P.T @ (d.qfrc_bias - d.qfrc_passive)
    r.M = r.C * (r.high - r.low)
    r.target = r.rhs - r.C @ r.low
    if not np.isfinite(r.M).all() or r.M.shape != (90, 428):
        raise ValueError("matrix")
    return fn


def supports(r, outer, allow_margin=False):
    m, d = r.m, r.d
    out = []
    placed = set()
    for c in d.contact:
        is_floor = r.floor in c.geom
        if not is_floor and r.equipment.bench not in c.geom:
            continue
        g = r.floor if is_floor else r.equipment.bench
        i = c.geom2 if c.geom1 == g else c.geom1
        b = m.geom_bodyid[i]
        if c.dim != 3 or abs(c.friction[0] - c.friction[1]) > 1e-12:
            raise ValueError("cone")
        n = np.array([0.0, 0.0, 1.0])
        pos = c.pos
        if not allow_margin:
            if is_floor:
                if c.dist > 1e-8:
                    continue
            else:
                if i in placed:
                    continue
                A = d.geom_xmat[i].reshape(3, 3)
                sz = m.geom_size[i]
                if m.geom_type[i] == mj.mjtGeom.mjGEOM_ELLIPSOID:
                    pos = d.geom_xpos[i] - A @ (sz**2 * A[2]) / np.linalg.norm(
                        sz * A[2]
                    )
                elif m.geom_type[i] == mj.mjtGeom.mjGEOM_CAPSULE:
                    pos = (
                        d.geom_xpos[i] - np.sign(A[2, 2]) * A[:, 2] * sz[1] - n * sz[0]
                    )
                elif m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
                    from lift_probe import blade_cloud

                    cloud = blade_cloud(m, d, i)
                    pos = cloud[cloud[:, 2].argmin()]
                else:
                    raise ValueError("bench shape")
                if np.any(abs(pos[:2] - d.geom_xpos[g, :2]) > m.geom_size[g, :2]):
                    raise ValueError("edge")
                if pos[2] - d.geom_xpos[g, 2] - m.geom_size[g, 2] > 1e-8:
                    continue
                placed.add(i)
        reported = c.frame[:3] * (1 if c.geom1 == g else -1)
        if not np.isfinite(reported).all() or reported[2] <= 0:
            raise ValueError("normal")
        if allow_margin:
            # Use the native contact point AND normal as a second, separate model.
            n = reported.copy()
        elif is_floor and np.linalg.norm(reported - n) > 1e-8:
            raise ValueError("floor normal")
        J = np.zeros((3, m.nv))
        mj.mj_jac(m, d, J, None, pos, b)
        out.append((m.body(b).name, (J @ r.P).T @ cone(n, c.friction[0], outer).T))
    if not allow_margin and r.equipment.variant == "bench":
        from lift_probe import blade_cloud

        g = r.equipment.bench
        for side in "rl":
            i = m.geom("scapula_" + side).id
            if i in placed:
                continue
            cloud = blade_cloud(m, d, i)
            pos = cloud[cloud[:, 2].argmin()]
            if abs(pos[2] - d.geom_xpos[g, 2] - m.geom_size[g, 2]) > 1e-8:
                continue
            if np.any(abs(pos[:2] - d.geom_xpos[g, :2]) > m.geom_size[g, :2]):
                raise ValueError("edge")
            if (
                m.geom_priority[i] != m.geom_priority[g]
                or max(m.geom_condim[i], m.geom_condim[g]) != 3
            ):
                raise ValueError("contact")
            J = np.zeros((3, m.nv))
            mj.mj_jac(m, d, J, None, pos, m.geom_bodyid[i])
            mu = max(m.geom_friction[i, 0], m.geom_friction[g, 0])
            out.append(
                (
                    "scapula_" + side,
                    (J @ r.P).T @ cone(np.array([0.0, 0.0, 1.0]), mu, outer).T,
                )
            )
    return out


def matrices(r, v, outer=False, margin=False):
    sites = list(pads(r))
    if v.endswith("_bar"):
        sites += list(back_sites(r))
    if max(abs(c[-1]) for c in sites) > 1e-6:
        raise ValueError("gap")
    J = columns(r, np.arange(90), sites, outer)
    blocks = supports(r, outer, margin)
    G = np.hstack([A for _, A in blocks])
    return J, G


def static(r, v, kg, outer=False, margin=False):
    J, G = matrices(r, v, outer, margin)
    load = np.r_[-kg * r.m.opt.gravity, np.zeros(3)]
    val, w, err = whole(r.M, r.target, J, G, load)
    return val, " ".join(np.array(r.names)[abs(w) > 1e-7]), err


def fit_forces(M, y, J, load):
    # Diagnostic only: no slack on human root or free shaft, least squared
    # unbalanced joint moments elsewhere. Never apply the residual to the rig.
    import clarabel as cl
    from scipy import sparse

    k, n = M.shape
    t = J.shape[1]
    A = np.vstack((np.c_[M, J[:k]], np.c_[np.zeros((6, n)), J[k:]]))
    I = np.eye(n + t)
    B = np.zeros((k + 6, k - 6))
    B[6:k] = np.eye(k - 6)
    C = np.block(
        [[A, B], [-I, np.zeros((n + t, k - 6))], [I[:n], np.zeros((n, k - 6))]]
    )
    b = np.r_[y, load, np.zeros(n + t), np.ones(n)]
    cfg = cl.DefaultSettings()
    cfg.verbose = False
    Q = sparse.diags(np.r_[np.zeros(n + t), np.ones(k - 6)], format="csc")
    sol = cl.DefaultSolver(
        Q,
        np.zeros(C.shape[1]),
        sparse.csc_matrix(C),
        b,
        [cl.ZeroConeT(k + 6), cl.NonnegativeConeT(2 * n + t)],
        cfg,
    ).solve()
    if str(sol.status) != "Solved":
        raise ValueError(str(sol.status))
    u = np.clip(sol.x[:n], 0.0, 1.0)
    f = np.maximum(sol.x[n : n + t], 0.0)
    gap = A @ np.r_[u, f] - np.r_[y, load]
    if not np.isfinite(gap).all() or max(abs(gap + B @ sol.x[n + t :])) > 1e-6:
        raise ValueError("unverified")
    return u, f, max(abs(gap))


def recruit(r, fn, v, kg):
    J, G = matrices(r, v)
    A = np.c_[J, np.vstack([G, np.zeros((6, G.shape[1]))])]
    load = np.r_[-kg * r.m.opt.gravity, np.zeros(3)]
    val, _w, _err = whole(r.M, r.target, J, G, load)
    x, f, _ = (effort if val < 1e-8 else fit_forces)(r.M, r.target, A, load)
    target = r.low + x * (r.high - r.low)
    act, real = invert(fn, r.start, r.end, target, r.low, r.high)
    gap = r.C @ real + A[:90] @ f - r.rhs
    if max(max(abs(gap[:6])), max(abs(A[90:] @ f - load))) > 1e-6:
        raise ValueError("root/rod")
    return act, real, float(max(abs(gap))), float(max(abs(real - target)))
