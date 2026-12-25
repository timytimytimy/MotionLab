"""Kinematic reachability only. The virtual cylinder is never a force source."""

import json

import mujoco as mj
import numpy as np
from body_cpu import fixture, project
from body_variant import lat_reference, mobilize
from scipy.optimize import least_squares


def build_probe(knee=None):
    s = fixture()
    mobilize(s)
    if knee is not None:
        from knee_frames import restore

        restore(s, knee)
    add_shaft(s)
    m = s.compile()
    lat_reference(m)
    return m


def add_shaft(s):
    s.worldbody.add_geom(
        name="shaft",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        size=[0.0145, 1.10, 0],
        quat=[2**-0.5, 2**-0.5, 0, 0],
        contype=0,
        conaffinity=0,
    )


def solve(
    m,
    flex=True,
    avoid=False,
    *,
    stance=False,
    domain=None,
    shared=False,
    record=None,
    separation=None,
    replay=None,
    reproject=False,
    straight_target=False,
    source_chart=None,
    heights=(0.225, 0.275, 0.325),
):
    if stance and not (flex and avoid):
        raise ValueError("stance requires full IK")
    d = mj.MjData(m)
    project(m, d)
    q0 = d.qpos[3:7].copy()
    floor = m.geom("floor").id
    # Lower both feet vertically to the collision floor.
    d.qpos[2] -= 0.12
    project(m, d)
    d.qpos[2] -= min(c.dist for c in d.contact if floor in c.geom)
    project(m, d)

    def rot(b):
        return d.body(b).xmat.reshape(3, 3).copy()

    feet = {s: (d.body("calcn_" + s).xpos.copy(), rot("calcn_" + s)) for s in "rl"}
    xbar = np.mean([d.body(b + "_r").xpos[0] for b in ["toes", "calcn"]])
    joints = [
        "hip_flexion",
        "knee_angle",
        "ankle_angle",
        "elv_angle",
        "shoulder_elv",
        "shoulder_rot",
        "elbow_flex",
        "pro_sup",
        "flexion",
        "deviation",
    ]
    ids = np.array([[m.joint(n + "_" + s).id for n in joints] for s in "rl"])
    for j in range(m.njnt):
        if (
            m.joint(j).name.startswith(("mcp", "pm", "md"))
            and "flexion" in m.joint(j).name
        ):
            d.qpos[m.jnt_qposadr[j]] = 0.6
    for s in "rl":
        d.joint("cmc_flexion_" + s).qpos[0] = 0.7
    a, b = m.eq_obj1id, m.eq_obj2id

    def state(x):
        d.qpos[0], d.qpos[2] = x[:2]
        mj.mju_mulQuat(
            d.qpos[3:7], np.array([np.cos(x[2] / 2), 0, np.sin(x[2] / 2), 0]), q0
        )
        d.qpos[m.jnt_qposadr[ids]] = x[3:13]
        if flex:
            d.joint("flex_extension").qpos[0] = x[13]
            d.joint("T12_L1_FE").qpos[0] = x[14]
            for side in "rl":
                for key, val in zip(
                    ["hip_adduction_", "hip_rotation_", "subtalar_angle_"], x[15:]
                ):
                    d.joint(key + side).qpos[0] = val
        if stance:
            nonlocal xbar
            xbar = x[-1]
        u = np.where(b < 0, 0, (d.qpos - m.qpos0)[m.jnt_qposadr[b]])
        d.qpos[m.jnt_qposadr[a]] = m.qpos0[m.jnt_qposadr[a]] + (
            m.eq_data[:, :5] * u[:, None] ** np.arange(5)
        ).sum(1)
        if source_chart:
            source_chart.apply(d)
        mj.mj_kinematics(m, d)

    def shin():
        distances = []
        for side in "rl":
            for i in [1, 2]:
                g = m.geom(side + "_tibia" + str(i) + "_col")
                body = d.body(int(g.bodyid[0]))
                R = body.xmat.reshape(3, 3)
                axis = np.empty(3)
                mj.mju_rotVecQuat(axis, np.array([0.0, 0.0, 1.0]), g.quat)
                u = (R @ axis)[[0, 2]]
                p = (body.xpos + R @ g.pos)[[0, 2]] - [xbar, height]
                along = np.clip(-p @ u / max(1e-12, u @ u), -g.size[1], g.size[1])
                distances.append(np.linalg.norm(p + along * u) - g.size[0] - 0.0145)
        return np.array(distances)

    def margins(x):
        state(x)
        limits = list(shin())
        if separation is not None:
            limits.extend(separation(m, d))
        if domain:
            for n, (lo, hi) in domain.items():
                points = []
                for i in [1, 2]:
                    site = m.site(f"{n}_{n}-P{i}")
                    b = d.body(int(site.bodyid[0]))
                    points.append(b.xpos + b.xmat.reshape(3, 3) @ site.pos)
                length = np.linalg.norm(points[0] - points[1])
                limits.extend([length - lo, hi - length])
        return np.array(limits)

    def residual(x):
        state(x)
        rows = []
        for s, sign in [("r", -1), ("l", 1)]:
            p, R = feet[s]
            if stance:
                c, z = np.cos(x[-2]), sign * np.sin(x[-2])
                R = np.array([[c, -z, 0], [z, c, 0], [0, 0, 1]]) @ R
                p = p.copy()
                p[1] = sign * x[-3]
            w = "lunate_" + s
            B = rot(w)
            grip = d.body(w).xpos + B @ [0, -0.075, 0.035 * sign]
            if source_chart:
                B = rot("capitate_" + s)
                grip = d.body("capitate_" + s).xpos + B @ (
                    [0, -0.075, 0.035 * sign] - m.body("capitate_" + s).pos
                )
            rows.extend(
                [
                    d.body("calcn_" + s).xpos - p,
                    0.1 * (rot("calcn_" + s) - R).flatten(),
                    grip - [xbar, 0.27 * sign, height],
                    0.1 * (B[:, 0] - [0, -sign, 0]),
                ]
            )
        dep = d.qpos[m.jnt_qposadr[a]]
        low, high = m.jnt_range[a].T
        return np.r_[
            np.concatenate(rows),
            dep - np.clip(dep, low, high),
            np.minimum(0, shin()) if avoid else np.zeros(4),
        ]

    lim = m.jnt_range[ids[0]]
    bounds = (np.r_[-0.6, 0.25, 0, lim[:, 0]], np.r_[0.4, 1.1, 1.57, lim[:, 1]])
    x = np.r_[-0.2, 0.65, 0.95, 1.8, 1.2, 0.25, 1.1, 0.9, 0.4, 0.05, 1.0, 0, 0]
    if flex:
        extra = np.stack(
            [
                m.joint(n).range
                for n in (
                    "flex_extension",
                    "T12_L1_FE",
                    "hip_adduction_r",
                    "hip_rotation_r",
                    "subtalar_angle_r",
                )
            ]
        )
        bounds = tuple(np.r_[v, e] for v, e in zip(bounds, extra.T))
        x = np.r_[x, -0.15, -0.1, 0.0, 0.0, 0.0]
    if stance:
        bounds = (
            np.r_[bounds[0], abs(feet["r"][0][1]), 0.0, d.body("calcn_r").xpos[0]],
            np.r_[bounds[1], 0.27, np.pi / 2, d.body("toes_r").xpos[0]],
        )
        x = np.r_[x, abs(feet["r"][0][1]), 0.0, xbar]
    if source_chart:
        for i, k in enumerate(joints):
            if k in source_chart.domain:
                low, high = source_chart.domain[k]
                bounds[0][i + 3] = max(bounds[0][i + 3], low)
                bounds[1][i + 3] = min(bounds[1][i + 3], high)
    if straight_target:
        if m.joint("elbow_flex_r").id != ids[0, 6]:
            raise ValueError("joint order")
        # IK target only. The physical elbow remains mobile.
        for limit in bounds:
            limit[9] = 0.0
    if shared and not stance:
        raise ValueError("shared requires stance")
    if replay is not None and len(replay) != len(heights):
        raise ValueError("replay")
    for index, height in enumerate(heights):
        m.geom("shaft").pos[:] = [xbar, 0, height]
        if replay is not None:
            from types import SimpleNamespace

            result = SimpleNamespace(x=replay[index], success=None)
            if reproject:
                from scipy.optimize import minimize

                if not stance or not flex or not avoid:
                    raise ValueError("requires stance")

                def feasible(v):
                    distances = margins(v)
                    values = d.qpos[m.jnt_qposadr[a]]
                    lo, hi = m.jnt_range[a].T
                    return np.r_[distances, values - lo, hi - values]

                seed = replay[index]
                limits = list(zip(*bounds))
                limits[-3:] = [(z, z) for z in seed[-3:]]
                result = minimize(
                    lambda v: sum((v - seed) ** 2),
                    seed,
                    method="SLSQP",
                    bounds=limits,
                    constraints=[dict(type="ineq", fun=feasible)],
                    options=dict(maxiter=70, ftol=1e-13),
                )
        elif stance:
            from scipy.optimize import minimize

            seed = np.clip(x, *bounds)

            def objective(v):
                return np.sum(residual(v) ** 2)

            result = minimize(
                objective,
                seed,
                method="SLSQP",
                bounds=list(zip(*bounds)),
                constraints=[dict(type="ineq", fun=margins)],
                options=dict(maxiter=350, ftol=1e-13),
            )
        else:
            result = least_squares(
                residual, np.clip(x, *bounds), bounds=bounds, max_nfev=350
            )
        x = result.x
        if shared:
            for limit in bounds:
                limit[-3:] = x[-3:]
        r = residual(x)
        m.geom("shaft").pos[:] = [xbar, 0, height]
        if source_chart:
            mj.mj_forward(m, d)
        else:
            project(m, d)
        errs = r[:36].reshape(2, -1)
        q = d.qpos[m.jnt_qposadr[1:]]
        ranges = m.jnt_range[1:]
        shaft = m.geom("shaft").id
        gap = min(
            mj.mj_geomDistance(
                m, d, shaft, m.geom(side + "_tibia" + str(i) + "_col").id, 1.0, None
            )
            for side in "rl"
            for i in [1, 2]
        )
        if record is not None:
            record(m, d, height)
        yield dict(
            donor_min_mm=1000
            * min(
                min(
                    d.actuator_length[m.actuator(n).id] - lo,
                    hi - d.actuator_length[m.actuator(n).id],
                )
                for n, (lo, hi) in domain.items()
            )
            if domain
            else None,
            stance=stance,
            avoid=avoid,
            shin_gap_mm=gap * 1000,
            flex=flex,
            height_m=height,
            success=result.success,
            solver_message=str(getattr(result, "message", "")),
            peak_foot_mm=max(np.linalg.norm(errs[:, :3], axis=1)) * 1000,
            peak_grip_mm=max(np.linalg.norm(errs[:, 12:15], axis=1)) * 1000,
            axis_deg=np.degrees(
                2 * np.arcsin(max(np.linalg.norm(errs[:, 15:], axis=1)) / 0.2)
            ),
            max_range_excess=max(0.0, max(q - ranges[:, 1]), max(ranges[:, 0] - q)),
            xbar=xbar,
            pose=x.tolist(),
            worst_pair=[
                m.geom(g).name or m.body(m.geom_bodyid[g]).name
                for g in min(d.contact, key=lambda c: c.dist).geom
            ]
            if d.ncon
            else [],
            peak_contact_mm=max([-1000 * c.dist for c in d.contact] + [0]),
        )


if __name__ == "__main__":
    print(
        json.dumps(
            [
                r
                for f, avoid in [(False, False), (True, False), (True, True)]
                for r in solve(build_probe(), f, avoid)
            ],
            indent=2,
        )
    )
