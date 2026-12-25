"""Experimental CPU variants. Keep the checkpoint-compatible baseline immutable."""

import mujoco as mj
import numpy as np
from body_cpu import fixture, independent, project
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

LAT = ("LAT1", "LAT1_left")
SC = ("sternoclavicular_r2", "sternoclavicular_r3")
AC = ("acromioclavicular_r2", "acromioclavicular_r3", "acromioclavicular_r1")
GH = ("elv_angle", "shoulder_elv", "shoulder_rot")


def mobilize(spec):
    # MS-Human T12/L1 axes in host coordinates. The host T12 mesh origin
    # is expressed in torso coordinates, not L1 coordinates.
    torso = spec.body("torso")
    if torso.parent.name != "lumbar1" or len(torso.joints):
        raise ValueError("unexpected spinal chain")
    for key, axis, limit in zip(
        ("FE", "LB", "AR"), np.eye(3)[[2, 0, 1]], (0.5, 0.3, 0.3)
    ):
        torso.add_joint(
            name="T12_L1_" + key,
            pos=spec.geom("torso_geom_1").pos,
            axis=axis,
            limited=True,
            range=[-limit, limit],
            type=mj.mjtJoint.mjJNT_HINGE,
        )


def release(spec, *, preserve_chart=False):
    # Remove the inverse rotations too. Otherwise the distal segment
    # continues to cancel the newly independent proximal rotation.
    virtual = [j for j in spec.joints if j.name.startswith(("unrotscap_", "unrothum_"))]
    names = {j.name for j in virtual} | {k + "_" + s for k in SC + AC for s in "rl"}
    eq = [e for e in spec.equalities if e.name1 in names]
    if len(virtual) != 10 or {e.name1 for e in eq} != names or len(eq) != 20:
        raise ValueError("unexpected shoulder chain")
    if preserve_chart:
        # The virtual rotations follow elevation, not the freed SC/AC coordinates.
        # They preserve the linked chart while allowing independent girdle motion.
        keep = {j.name for j in virtual}
        for e in eq:
            if e.name1 in keep:
                if e.name2 != "shoulder_elv_" + e.name1[-1]:
                    raise ValueError(e.name1)
            else:
                spec.delete(e)
        return
    for obj in eq + virtual:
        spec.delete(obj)


def lat_reference(m):
    # MoBL NoTremor v1 LAT1. Constant pennation projection to a rigid
    # tendon Hill actuator, independent of the evaluation pose grid.
    cos = np.cos(0.43633231)
    for name in LAT:
        a = m.actuator(name)
        if not np.allclose(a.lengthrange, [0.377294, 0.45406]):
            raise ValueError(name)
        for p in (a.gainprm, a.biasprm):
            p[:2] = (a.lengthrange - 0.12) / (0.254 * cos)
            p[2] = 290.5 * cos


def build(shoulders=False):
    s = fixture()
    mobilize(s)
    if shoulders:
        release(s)
    m = s.compile()
    lat_reference(m)
    return m


def spinal(m):
    d = mj.MjData(m)
    j = m.joint("T12_L1_FE")
    ids = [m.actuator("LTpT_T1_" + s).id for s in "rl"]
    rows = []
    for deg in (-5, 0, 5):
        q = np.deg2rad(deg)
        lengths = []
        for delta in (-1e-6, 1e-6, 0):
            d.qpos[j.qposadr[0]] = q + delta
            project(m, d)
            lengths.append(d.actuator_length[ids].copy())
        fd = (lengths[0] - lengths[1]) / 2e-6
        J = np.empty((m.nu, m.nv))
        mj.mju_sparse2dense(
            J, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind
        )
        arm = -J[ids, j.dofadr[0]]
        before = d.actuator_force[ids].copy()
        d.act[m.actuator_actadr[ids]] = 1
        mj.mj_forward(m, d)
        gain = abs(d.actuator_force[ids] - before)
        d.act[:] = 0
        rows.append(
            dict(
                deg=deg,
                arm_m=arm.tolist(),
                error_m=float(max(abs(fd - arm))),
                active_Nm=(gain * arm).tolist(),
            )
        )
    return rows


def shoulders(m):
    rows = []
    for side in "rl":
        d = mj.MjData(m)

        def ids(keys):
            return np.array([m.joint(k + "_" + side).id for k in keys])

        def rot(name):
            return Rotation.from_matrix(
                d.body(name + "_" + side).xmat.reshape(3, 3).copy()
            )

        gh = ids(GH)
        scac = ids(SC + AC)
        if not set(scac) <= set(independent(m)):
            raise ValueError("still coupled")
        d.qpos[m.jnt_qposadr[gh]] = [0, 1, 0]
        d.qpos[m.jnt_qposadr[scac]] = m.jnt_range[scac].mean(axis=1)
        project(m, d)
        target = rot("humerus")
        initial = rot("scapula")
        start = d.body("humerus_" + side).xpos.copy()
        q0 = d.qpos.copy()

        def residual(x):
            d.qpos[m.jnt_qposadr[gh]] = x
            project(m, d)
            return (target.inv() * rot("humerus")).as_rotvec()

        for idx in scac:
            d.qpos[:] = q0
            d.qpos[m.jnt_qposadr[idx]] += np.deg2rad(3)
            fit = least_squares(
                residual,
                d.qpos[m.jnt_qposadr[gh]],
                bounds=m.jnt_range[gh].T,
                gtol=1e-12,
            )
            err = np.linalg.norm(residual(fit.x))
            lim = m.jnt_range[1:]
            q = d.qpos[m.jnt_qposadr[1:]]
            if not fit.success or np.any(
                (q < lim[:, 0] - 1e-6) | (q > lim[:, 1] + 1e-6)
            ):
                raise ValueError("IK exceeded bounds")
            rows.append(
                dict(
                    axis=m.joint(idx).name,
                    scap_deg=np.rad2deg((initial.inv() * rot("scapula")).magnitude()),
                    error_rad=err,
                    head_shift_m=np.linalg.norm(d.body("humerus_" + side).xpos - start),
                )
            )
    return rows


def fixed_humerus(m):
    from scipy.optimize import linprog
    from standing_cpu import torque_map

    rows = []
    for side in "rl":
        d = mj.MjData(m)
        ids = np.array([m.joint(k + "_" + side).id for k in SC + AC + GH])
        adr = m.jnt_qposadr[ids]
        d.qpos[adr[:5]] = m.jnt_range[ids[:5]].mean(axis=1)
        d.qpos[adr[5:]] = [0, 1, 0]
        P = project(m, d)
        cols = [list(independent(m)).index(i) for i in ids]
        A = P[:, cols].T @ torque_map(m, d)[1]
        # Positive-only activation. Require zero incremental torque on the
        # remaining seven axes, allowing external support elsewhere.
        capacity = []
        for i in range(5):
            B = np.delete(A, i, 0)
            pair = []
            for sign in [-1, 1]:
                result = linprog(-sign * A[i], A_eq=B, b_eq=np.zeros(7), bounds=(0, 1))
                if not result.success:
                    raise ValueError(result.message)
                pair.append(abs(result.fun))
            capacity.append(pair)
        hum = d.body("humerus_" + side)
        scap = d.body("scapula_" + side)

        def orientation(body):
            return Rotation.from_matrix(body.xmat.reshape(3, 3).copy())

        ref = orientation(hum)
        base = orientation(scap)
        p = hum.xpos.copy()
        rest = d.qpos.copy()
        free = np.delete(ids, 2)

        def residual(x):
            d.qpos[m.jnt_qposadr[free]] = x
            project(m, d)
            return np.r_[
                10 * (hum.xpos - p), (ref.inv() * orientation(hum)).as_rotvec()
            ]

        for deg in [-3, 3]:
            d.qpos[:] = rest
            d.qpos[adr[2]] += np.deg2rad(deg)
            fit = least_squares(
                residual,
                d.qpos[m.jnt_qposadr[free]],
                bounds=m.jnt_range[free].T,
                method="dogbox",
                gtol=1e-10,
                max_nfev=60,
            )
            r = residual(fit.x)
            q = d.qpos[m.jnt_qposadr[1:]]
            if not fit.success or np.any(
                (q < m.jnt_range[1:, 0] - 1e-6) | (q > m.jnt_range[1:, 1] + 1e-6)
            ):
                raise ValueError("fixed humerus IK")
            tangent = (d.qpos[adr] - rest[adr]) / np.deg2rad(deg)
            work = tangent @ A
            rows.append(
                dict(
                    side=side,
                    command_deg=deg,
                    scap_deg=np.rad2deg((base.inv() * orientation(scap)).magnitude()),
                    position_m=np.linalg.norm(r[:3]) / 10,
                    error_rad=np.linalg.norm(r[3:]),
                    rank=int(np.linalg.matrix_rank(A)),
                    basis_capacity_Nm=capacity,
                    secant_Nm=[work.clip(max=0).sum(), work.clip(min=0).sum()],
                )
            )
    return rows
