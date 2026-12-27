"""Offline short-horizon excitation trajectory optimization. No policy at replay."""

import argparse
import json
import os
from pathlib import Path

import clarabel as cl
import mujoco as mj
import numpy as np
from body_rollout import cone_step
from high_knee import check_model, model_id
from mechanics import arms
from rib_backward import DiscreteTrial
from squat_bank import configure
from web_body import record as body_record


def solve(A, y, prior, reg, margins=None):
    n = len(prior)
    eye = np.eye(n)
    H = A.T @ A + reg * eye
    if margins is not None:
        # Each affine contact margin should be >= 0. Penalise the infeasible
        # part only. These are proposal costs, never applied reaction forces.
        count = len(margins)
        Q = np.eye(n + count)
        Q[:n, :n] = H
        u, _ = cone_step(
            Q,
            np.r_[A.T @ y + reg * prior, np.zeros(count)],
            np.vstack(
                [
                    np.eye(n + count),
                    -np.eye(n + count)[:n],
                    np.hstack([margins[:, 1:], np.eye(count)]),
                ]
            ),
            np.r_[np.zeros(n + count), np.ones(n), margins[:, 0]],
            [cl.NonnegativeConeT(2 * (n + count))],
        )
        return np.clip(u[:n], 0, 1)
    u, _ = cone_step(
        H,
        A.T @ y + reg * prior,
        np.vstack([eye, -eye]),
        np.r_[np.zeros(n), np.ones(n)],
        [cl.NonnegativeConeT(2 * n)],
    )
    return np.clip(u, 0, 1)


def forecast(case, L, vel, state, x, u, params, steps):
    up, down, smooth = params.T
    if smooth.any():
        raise ValueError("expected unsmoothed activation")
    total = 0.0
    for i in range(steps):
        state, f, _err = case.step(L + vel * (i * 0.0005), state, x, 0.0005)
        total += f
        scale = 0.5 + 1.5 * x
        x = x + 0.0005 * (u - x) / np.where(u > x, up * scale, down / scale)
    return total / steps


def plan(
    e,
    ref,
    i,
    guess,
    window,
    reg,
    isometric=False,
    centroid=False,
    balance_load=False,
    support=False,
    cone=False,
    segment=False,
    stationary_feet=False,
    pressure_course=None,
):
    live = e.session.live
    k = live.knee
    b = e.session.cache["reset"][0]
    _, src, state = live.boundary
    m = e.m
    d = mj.MjData(m)
    d.qpos[:] = src.qpos
    d.qvel[:] = src.qvel
    mj.mj_step1(m, d)
    b.routes.apply(m, d)
    c = k.chart(d)
    P = k.P.copy()
    R = arms(m, d, P)[b.ids].T
    M = np.empty((m.nv, m.nv))
    mj.mj_fullM(m, M, d.qM)
    T = window * 0.01
    H = P.T @ M @ P + T * 0.5 * (P.T * m.dof_damping) @ P
    bias = P.T @ (M @ c + d.qfrc_bias - d.qfrc_passive)
    if k.tissue is not None:
        bias -= P.T @ k.tissue.apply(m, d)
    J = np.empty((d.nefc, m.nv))
    if mj.mj_isSparse(m):
        mj.mju_sparse2dense(J, d.efc_J, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind)
    else:
        J[:] = d.efc_J.reshape(J.shape)
    B = J @ P
    # Implicit mean contact acceleration over a window, sticking model for proposals.
    K, D, imp, _ = d.efc_KBIP.T
    G = K * imp
    H += (B.T * (d.efc_D * (1 + T * 0.5 * D + G * T * T / 6))) @ B
    bias += B.T @ (d.efc_D * (J @ c - d.efc_aref + G * T * 0.5 * d.efc_vel))
    if i:
        bias -= P.T @ e.extra_tau
        bias -= e.surface.G.T @ e.surface.history[-1][1]
    v = d.qvel[k.keep]
    L = d.actuator_length[b.ids].copy()
    speed = -R.T @ v
    act = live.drive.history[-1][:416]

    def forces(u, delta=0):
        return forecast(
            b.case,
            L,
            np.zeros_like(speed) if isometric else speed + delta,
            state.copy(),
            act,
            u,
            live.drive.base.params,
            20 * window,
        )

    init = guess[:416]
    f = forces(init)
    grad = (forces(init, 0.0001) - f) / 0.0001
    du = np.where(init > 0.5, -0.0001, 0.0001)
    slope = (forces(init + du) - f) / du
    H += (R * (np.maximum(grad, 0) * T * 0.5)) @ R.T
    j = min(i + window, len(ref[0]) - 1)
    dx = np.empty(m.nv)
    mj.mj_differentiatePos(m, dx, T, src.qpos, ref[0][j])
    # Least squares terminal displacement and velocity errors, mass metric.
    desired = (0.5 * 2 * (dx[k.keep] - v) + 0.5 * (ref[1][j, k.keep] - v)) / T
    idx = np.flatnonzero(abs(R * slope).max(0) > 1e-8)
    jac = R[:, idx] * slope[idx]
    offset = R @ f - bias - jac @ init[idx]
    acc = np.linalg.solve(H, np.column_stack((offset, jac)))
    weight = np.linalg.cholesky(P.T @ M @ P).T
    if segment:
        # Mass metric alone underweights relative motion between adjacent
        # segments. Score predicted angular errors in the offline QP too.
        rows = []
        for group in (
            ("flex_extension", "L4_L5_FE", "L3_L4_FE", "L2_L3_FE", "L1_L2_FE"),
            ("T12_L1_FE",),
        ):
            rows.append(sum(P[m.joint(name).dofadr[0]] for name in group))
        weight = np.vstack(
            [weight, np.sqrt(m.body_subtreemass[1]) * 0.15 * np.array(rows)]
        )
    if centroid:
        # Add task-space terminal displacement and momentum errors for the
        # whole body. Only the proposal metric changes, never simulation.
        Jcom = np.empty((3, m.nv))
        mj.mj_jacSubtreeCom(m, d, Jcom, 1)
        target = mj.MjData(m)
        target.qpos[:] = ref[0][j]
        target.qvel[:] = ref[1][j]
        mj.mj_kinematics(m, target)
        mj.mj_comPos(m, target)
        mj.mj_comVel(m, target)
        mj.mj_subtreeVel(m, target)
        displacement = (target.subtree_com[1] - d.subtree_com[1]) / T
        velocity = Jcom @ d.qvel
        mean_acc = (
            displacement - velocity + 0.5 * (target.subtree_linvel[1] - velocity)
        ) / T
        priority = np.sqrt(m.body_subtreemass[1] * 3)
        lhs = np.vstack([weight @ acc[:, 1:], priority * (Jcom @ P @ acc[:, 1:])])
        rhs = np.r_[
            weight @ (desired - acc[:, 0]), priority * (mean_acc - Jcom @ P @ acc[:, 0])
        ]
    else:
        lhs, rhs = weight @ acc[:, 1:], weight @ (desired - acc[:, 0])
    if balance_load:
        # Soft bilateral load sharing cost for symmetric demonstrations. B's
        # root translation columns map each constraint force to world XYZ.
        # Use the same local contact approximation as the acceleration model.
        sides = {}
        for contact in d.contact:
            if m.geom("floor").id not in contact.geom or contact.efc_address < 0:
                continue
            name = m.body(int(max(m.geom_bodyid[contact.geom]))).name
            if name.endswith(("_l", "_r")):
                sides[contact.efc_address] = 1 if name.endswith("_l") else -1
        if len(set(sides.values())) == 2:
            sign = np.array(
                [
                    sides.get(c.efc_address, 0) if c.efc_address >= 0 else 0
                    for c in d.contact
                ]
            )
            rows = d.efc_type >= int(mj.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
            diff = (B[rows, :3].T * sign[d.efc_id[rows]]) / np.sqrt(
                m.body_subtreemass[1]
            )
            gain = d.efc_D * (1 + T * 0.5 * D + G * T * T / 6)
            base_force = d.efc_D * (d.efc_aref - J @ c - G * T * 0.5 * d.efc_vel)
            load = diff @ (gain[rows, None] * B[rows]) @ acc
            lhs = np.vstack([lhs, load[:, 1:]])
            rhs = np.r_[rhs, diff @ base_force[rows] - load[:, 0]]
    if support or stationary_feet:
        # Soft foot landmark costs in the offline excitation QP only.
        dest = mj.MjData(m)
        dest.qpos[:] = ref[0][j]
        mj.mj_kinematics(m, dest)
        for body in ("calcn_r", "calcn_l", "toes_r", "toes_l"):
            jac = np.empty((3, m.nv))
            mj.mj_jacBody(m, d, jac, None, m.body(body).id)
            residual = (dest.body(body).xpos - d.body(body).xpos) / T
            # Once slip occurs, a return to the original foot position
            # induces more sliding. Only price predicted foot velocity.
            target_acc = (
                -(jac @ d.qvel) if stationary_feet else residual - 1.5 * (jac @ d.qvel)
            ) / T
            task = (jac @ P) @ acc
            factor = np.sqrt(m.body_subtreemass[1] / 4)
            lhs = np.vstack([lhs, factor * task[:, 1:]])
            rhs = np.r_[rhs, factor * (target_acc - task[:, 0])]
    margins = None
    if cone or pressure_course is not None:
        gain = d.efc_D * (1 + T * 0.5 * D + G * T * T / 6)
        pred = -(gain[:, None] * B) @ acc
        pred[:, 0] += d.efc_D * (d.efc_aref - J @ c - G * T * 0.5 * d.efc_vel)
        if pressure_course is not None:
            from web_pressure import costs

            predicted, target = costs(m, d, B, pred, pressure_course, i, j)
            lhs = np.vstack([lhs, predicted[:, 1:]])
            rhs = np.r_[rhs, target - predicted[:, 0]]
        blocks = []
        for contact in d.contact:
            row = contact.efc_address
            if row < 0 or m.geom("floor").id not in contact.geom:
                continue
            if contact.dim < 3:
                continue
            normal = pred[row]
            fx, fy = pred[row + 1 : row + 3] / contact.friction[:2, None]
            blocks.extend([normal + u * fx + v * fy for u in (-1, 1) for v in (-1, 1)])
        if blocks and cone:
            margins = np.asarray(blocks) / np.sqrt(m.body_subtreemass[1])
    cmd = guess.copy()
    cmd[idx] = solve(lhs, rhs, init[idx], reg, margins)
    return cmd


def run(a, *, branch=None, pulse=None):
    if a.window < 1 or a.reg <= 0 or not np.isfinite(a.reg):
        raise ValueError("invalid optimization settings")
    from squat_distill import stance_pose

    stance = (
        stance_pose(Path(os.environ["D"]), a.stance) if a.stance != "native" else None
    )
    e = DiscreteTrial(stance=stance, task="dip", posture="girdle", ms=0.5, horizon=300)
    e.enable_contact()
    e.reset(seed=7)
    e.goal = a.goal * 0.001
    configure(e)

    def observe(_, F, R):
        e.extra_tau = R.T @ F

    e.session.live.joint.force_observer = observe
    tag = f"{a.stance}-{a.style}-{a.goal}.npz"
    with np.load(a.root / "native" / tag) as f:
        check_model(f)
        if (
            f["goal_mm"] != a.goal
            or f["dt"] != 0.01
            or f["bar_kg"]
            or f["reset_allowed"]
            or f["provenance"] != "synthetic-web-ik"
            or f["target_stance"] != a.stance
        ):
            raise ValueError("invalid Web reference")
        ref = f["qpos"], f["qvel"]

    with np.load(a.root / "check" / tag) as f:
        check_model(f)
        if f["goal_mm"] != a.goal or f["stance"] != a.stance or f["verified"]:
            raise ValueError("expected unverified inverse seed")
        ref[0][:, 2] += float(f["alignment_z_m"])
        np.testing.assert_allclose(ref[0][0], e.fk.qpos, rtol=0, atol=1e-7)
        seq = f["u"]
        if seq.shape != (len(ref[0]) + 49, 438) or not np.all((seq >= 0) & (seq <= 1)):
            raise ValueError("excitation seed")
        np.testing.assert_allclose(e.fk.qpos, f["q0"], rtol=0, atol=2e-15)
        np.testing.assert_array_equal(e.session.names, f["names"])
    # Use the remaining episode budget to optimize recovery after the reference ends.
    if a.finish and len(seq) < 300:
        seq = np.pad(seq, ((0, 300 - len(seq)), (0, 0)), mode="edge")
    prefix = []
    if a.refine is not None:
        with np.load(a.refine) as f:
            check_model(f)
            np.testing.assert_array_equal(f["names"], e.session.names)
            np.testing.assert_array_equal(f["qpos"][0], e.fk.qpos)
            if (
                str(f["stance"]) != a.stance
                or int(f["goal_mm"]) != a.goal
                or str(f["reason"]) != "timeout"
            ):
                raise ValueError("expected a matched timeout")
            prefix = f["u"][: len(ref[0]) - 1]
            if prefix.shape != (len(ref[0]) - 1, 438) or not np.all(
                (prefix >= 0) & (prefix <= 1)
            ):
                raise ValueError("invalid command prefix")
        # Reuse the search result up to the end of motion. At rest the
        # terminal target has zero velocity, not the final finite difference.
        ref[1][-1] = 0
    if branch is not None:
        if (
            a.refine is not None
            or not 0 < len(branch) < len(seq)
            or branch.shape[1:] != (438,)
            or not np.all((branch >= 0) & (branch <= 1))
        ):
            raise ValueError("invalid recovery prefix")
        prefix = branch
        e.session.live.knee.test_push = pulse
    course = None
    if a.pressure:
        from web_pressure import targets

        course = targets(e.m, *ref)
        print("required CoP margin mm", 1000 * course[3].min(), flush=True)
    commands = []
    q = [e.fk.qpos.copy()]
    depth = []
    act = [e.bias.copy()]
    hips = [int(e.m.joint("hip_flexion_" + s).qposadr[0]) for s in "rl"]
    try:
        for i, seed in enumerate(seq):
            settle = a.settle and i >= len(ref[0]) - 1
            if settle:
                ref[1][-1] = 0
            cmd = (
                prefix[i]
                if i < len(prefix)
                else plan(
                    e,
                    ref,
                    i,
                    seed,
                    a.window,
                    a.reg,
                    a.isometric,
                    a.centroid,
                    a.balance_load,
                    a.support or settle,
                    a.cone and not settle,
                    a.segment and not settle,
                    a.stationary_feet,
                    None if settle else course,
                )
                if i
                else seed
            )
            _, _, end, cut, info = e.step(cmd - e.bias)
            if not info["valid_transition"]:
                raise ValueError(info)
            commands.append(cmd)
            q.append(e.fk.qpos.copy())
            depth.append(1000 * (e.z0 - e.com[2]))
            act.append(e.session.live.drive.history[-1].copy())
            if i % 10 == 9 or end or cut:
                print(
                    i + 1,
                    round(depth[-1], 2),
                    round(np.rad2deg((q[-1] - q[0])[hips].mean()), 2),
                    round(info["support_N"]),
                    e.lock,
                    info["bottom"],
                    info["stable"],
                    round(info["slip_m"] * 1000, 2),
                    info["terms"]["feet"],
                    round(info["terms"]["balance"], 3),
                    round(info["terms"]["torso"], 3),
                    info["reason"],
                    flush=True,
                )
            if end or cut:
                break
        np.savez(
            a.out,
            knee_model=model_id(),
            **body_record(e),
            tissue=e.session.live.knee.tissue.history
            if e.session.live.knee.tissue is not None
            else [],
            limits=json.dumps(e.session.live.knee.stops.foot_report(e.m)),
            u=commands,
            qpos=q,
            depth=depth,
            act=act,
            names=e.session.names,
            reason=info["reason"] if end or cut else "sequence_end",
            lock=e.lock,
            window=a.window,
            style=a.style,
            centroid=a.centroid,
            balance_load=a.balance_load,
            isometric=a.isometric,
            goal_mm=a.goal,
            stance=a.stance,
        )
    finally:
        e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--settle", action="store_true")
    p.add_argument("--pressure", action="store_true")
    p.add_argument("--refine", type=Path)
    p.add_argument("--stationary-feet", action="store_true")
    p.add_argument("--segment", action="store_true")
    p.add_argument("--cone", action="store_true")
    p.add_argument("--support", action="store_true")
    p.add_argument("--balance-load", action="store_true")
    p.add_argument("--finish", action="store_true")
    p.add_argument("--stance", default="native")
    p.add_argument("--style", type=int, choices=[31, 33, 35, 37, 39], default=35)
    p.add_argument("--goal", type=int, default=60)
    p.add_argument("--window", type=int, default=4)
    p.add_argument("--reg", type=float, default=1.0)
    p.add_argument("--isometric", action="store_true")
    p.add_argument("--centroid", action="store_true")
    run(p.parse_args())
