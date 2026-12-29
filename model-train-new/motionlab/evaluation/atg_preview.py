"""Read reference positions back through MuJoCo. This is FK, never a dynamics pass."""

import numpy as np
from scipy.spatial.transform import Rotation

from motionlab.body.anatomy import FEET, measurements
from motionlab.body.foot_axis import toe_axis
from motionlab.body.physics import independent, mj
from motionlab.body.spine import relative
from scipy.spatial import ConvexHull
from motionlab.tasks.atg_preview import check

TRACK = (
    "pelvis",
    "head",
    "tibia_r",
    "tibia_l",
    "talus_r",
    "talus_l",
    "toes_r",
    "toes_l",
)


def inspect(m, data, stand, *, validate=True):
    q, v, t = (data[name] for name in ("qpos", "qvel", "time_s"))
    if (
        q.shape != (len(t), m.nq)
        or v.shape != (len(t), m.nv)
        or not np.allclose(t, np.arange(len(t)) * m.opt.timestep, atol=1e-12, rtol=0)
        or not np.isfinite(q).all()
        or not np.isfinite(v).all()
    ):
        raise ValueError("Invalid time or joint sample")
    np.testing.assert_allclose(stand, q[0], atol=1e-10, rtol=0)
    d = mj.MjData(m)
    feet = [m.body(k).id for k in FEET]
    pts = [m.body(k).id for k in TRACK]
    hip = [m.body("femur_" + s).id for s in "rl"]
    tendons = [m.tendon("thigh_calf_" + s).id for s in "rl"]
    xyz, soles, directions, com, low, compression = [], [], [], [], [], []
    trunk, conflicts, base = [], 0, []
    contact_frames = 0
    unexpected_support = 0
    floor = m.geom("floor").id
    for pose in q:
        d.qpos[:] = pose
        mj.mj_fwdPosition(m, d)
        trunk.append(relative(d))
        grounded = set()
        collision = False
        for contact in d.contact:
            if contact.dist > 0:
                continue
            if floor not in contact.geom:
                collision |= contact.dist < 0
                continue
            if len(trunk) == 1:
                base.append(contact.pos[:2].copy())
            ground_body = m.geom_bodyid[
                contact.geom2 if contact.geom1 == floor else contact.geom1
            ]
            grounded.add(ground_body)
        conflicts += int(collision)
        contact_frames += int(set(feet).issubset(grounded))
        unexpected_support += int(bool(grounded.difference(feet)))
        xyz.append(d.xpos[pts])
        soles.append(d.xpos[feet])
        directions.append(d.xmat[feet].reshape(4, 3, 3))
        com.append(d.subtree_com[1].copy())
        low.append(1000 * (d.xpos[pts[2:4], 2] - d.xpos[hip, 2]))
        compression.append(
            1000 * (m.tendon_lengthspring[tendons, 0] - d.ten_length[tendons])
        )
    xyz, soles, directions, com = map(np.asarray, (xyz, soles, directions, com))
    err = directions @ directions[0].transpose(0, 2, 1)
    rotation = Rotation.from_matrix(err.reshape(-1, 3, 3)).magnitude()
    lumbar_rot = Rotation.from_matrix(np.stack(trunk) @ trunk[0].T)
    spine_change = np.degrees(lumbar_rot.magnitude())
    eq = ConvexHull(np.asarray(base)).equations if len(base) >= 3 else None
    support = (
        -np.max(com[:, :2] @ eq[:, :2].T + eq[:, 2], axis=1) * 1000
        if eq is not None
        else np.full(len(t), -1.0)
    )
    drop = 1000 * (com[0] - com)
    ids = independent(m)
    angles = q[:, m.jnt_qposadr]
    margin = np.minimum(angles - m.jnt_range[:, 0], m.jnt_range[:, 1] - angles)
    a, b = m.eq_obj1id, m.eq_obj2id
    rel = angles - m.qpos0[m.jnt_qposadr]
    u = np.where(b < 0, 0.0, rel[:, b])
    coupled = (m.eq_data[:, :5] * u[:, :, None] ** np.arange(5)).sum(axis=2)
    depth = drop[:, 2]
    peak = int(depth.argmax())
    if peak == 0 or peak >= len(t) - 1:
        raise ValueError("The preview requires a complete descent and ascent")
    lumbar = angles[:, m.joint("flex_extension").id]
    velocity = np.gradient(xyz, t, axis=0)
    velocity[np.all(v == 0, axis=1)] = 0
    trace = dict(
        points_m=xyz,
        velocity_mps=velocity,
        com_m=com,
        hip_below_knee_mm=np.asarray(low),
        compression_mm=np.asarray(compression),
        depth_mm=depth,
        lumbar_deg=np.degrees(lumbar - lumbar[0]),
        lumbar_relative_deg=spine_change,
        lumbar_rotation_vector_deg=lumbar_rot.as_rotvec(degrees=True),
        support_margin_mm=support,
    )
    for name in (
        "knee_angle",
        "hip_flexion",
        "hip_adduction",
        "hip_rotation",
        "ankle_angle",
    ):
        trace[name + "_deg"] = np.degrees(
            angles[:, [m.joint(name + "_" + s).id for s in "rl"]]
        )
    if not all(np.isfinite(x).all() for x in trace.values()):
        raise ValueError("Non-finite forward kinematics")
    row = dict(
        planted_frames=contact_frames,
        other_support_frames=unexpected_support,
        heel_mm=1000 * measurements(m, stand)[0],
        toe_deg=np.mean(toe_axis(m, stand)),
        bottom_frame=peak,
        depth_mm=depth[peak],
        hip_below_knee_mm=min(low[peak]),
        min_compression_mm=min(compression[peak]),
        knee_deg=trace["knee_angle_deg"][peak].mean(),
        hip_deg=trace["hip_flexion_deg"][peak].mean(),
        ankle_deg=trace["ankle_angle_deg"][peak].mean(),
        lumbar_change_deg=spine_change[peak],
        l5_local_deg=trace["lumbar_deg"][peak],
        spine_max_deg=spine_change.max(),
        spine_initial_deg=np.degrees(Rotation.from_matrix(trunk[0]).magnitude()),
        self_contact_frames=conflicts,
        support_margin_mm=support.min(),
        hip_abduction_deg=-trace["hip_adduction_deg"][peak].mean(),
        hip_rotation_deg=trace["hip_rotation_deg"][peak].mean(),
        horizontal_mm=np.max(np.abs(drop[:, :2])),
        foot_mm=1000 * np.linalg.norm(soles - soles[0], axis=2).max(),
        foot_deg=np.degrees(rotation.max()),
        min_head_m=xyz[:, 1, 2].min(),
        margin_deg=np.degrees(margin[:, ids].min()),
        max_limit_error=max(0.0, -margin[:, m.jnt_limited.astype(bool)].min()),
        coupling_error=np.abs(rel[:, a] - coupled).max(),
        return_error=np.abs(q[t >= t[-1] - 0.5] - stand).max(),
        end_speed=np.abs(v[t >= t[-1] - 0.5]).max(),
    )
    if validate:
        check(trace, row)
    return trace, row
