"""Short native open-loop probes, without changing primary knee stops or recruitment."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from joint_start import Joint
from knee_stops import schema, source_stops
from native_contact import native
from native_report import save
from shoulder_seed import Transfer


def stance_seed(
    folder,
    deg,
    pitch=True,
    *,
    equilibrium=None,
    audit=None,
    max_nfev=100,
    neutral=False,
):
    """One-time FK initialization. The stepping loop never sees the target."""
    transfer = Transfer(folder, chart="source")

    def start(body, ex):
        if equilibrium is not None:
            if equilibrium not in ("static", "legacy"):
                raise ValueError("initialization")
            body.fiber_start = equilibrium
        if hasattr(audit, "support"):
            body.support_audit = audit.support
        pose = transfer(body, ex)
        if hasattr(audit, "arm_pose"):
            audit.arm_pose(pose, ex.m)
        from physics_probe import clearance
        from scipy.optimize import least_squares

        m = ex.m
        d = mj.MjData(m)
        d.qpos[:7] = body.root
        ids = [
            i
            for i in range(m.ngeom)
            if m.geom_contype[i]
            and m.body(m.geom_bodyid[i]).name.startswith(("calcn_", "toes_"))
        ]

        def metrics():
            ex.forward(d, pose)
            return np.r_[
                clearance(m, d, np.array(ids)),
                d.subtree_com[1, 0] - d.geom_xpos[ids, 0].mean(),
            ]

        ref = metrics()
        for side in "rl":
            pose["knee_angle_" + side] = np.deg2rad(deg)

        from scipy.spatial.transform import Rotation

        origin = Rotation.from_quat(np.roll(body.root[3:7], -1))

        def errors(x):
            d.qpos[2] = x[0]
            if pitch:
                d.qpos[3:7] = np.roll(
                    (Rotation.from_rotvec([0, x[1], 0]) * origin).as_quat(), 1
                )
            else:
                pose["flex_extension"] = x[1]
            for side in "rl":
                pose["hip_flexion_" + side] = x[2]
                pose["ankle_angle_" + side] = x[3]
            return metrics() - ref

        bounds = np.vstack(
            [
                [-np.inf, np.inf],
                *[
                    m.joint(n).range
                    for n in ("flex_extension", "hip_flexion_r", "ankle_angle_r")
                ],
            ]
        ).T
        if pitch:
            bounds[:, 1] = [-np.pi / 2, np.pi / 2]
        x = [body.root[2], 0, np.radians(deg * 0.65), np.radians(min(25, deg * 0.4))]
        if neutral:

            def fixed(y):
                return errors([y[0], 0.0, y[1], y[2]])

            fit = least_squares(
                fixed,
                np.array(x)[[0, 2, 3]],
                bounds=bounds[:, [0, 2, 3]],
                max_nfev=max_nfev,
            )
            fit.x = np.insert(fit.x, 1, 0.0)
        else:
            fit = least_squares(errors, x, bounds=bounds, max_nfev=max_nfev)
        if not fit.success:
            raise ValueError("stance")
        errors(fit.x)
        body.root[:] = d.qpos[:7]
        return pose

    return start


def probe(folder, lib, ms, deg, source, pitch=False, *, equilibrium=None, audit=None):
    class Setup(Joint):
        def add(self, s):
            self.include_levator = getattr(audit, "include_levator", False)
            super().add(s)
            if source:
                source_stops(s, folder)

    start = stance_seed(folder, deg, pitch, equilibrium=equilibrium, audit=audit)

    keys = [n for n, *_ in schema(folder)]
    rows = []

    def watch(m, d, t):
        if hasattr(audit, "observe"):
            audit.observe(m, d, t)
        limit = d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT
        tau = np.bincount(
            d.efc_id[limit], weights=abs(d.efc_force[limit]), minlength=m.njnt
        )
        row = []
        for kind in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE):
            row.append(
                sum(tau[m.joint(n).id] for n in keys if m.joint(n).type[0] == kind)
            )
        row.append(sum(tau[m.joint("knee_angle_" + s).id] for s in "rl"))
        row.append(np.rad2deg(d.joint("knee_angle_r").qpos[0]))
        rows.append(row)

    drive = Setup(folder)
    if audit is not None:
        drive.audit = audit
        if hasattr(audit, "force_observer"):
            drive.force_observer = audit.force_observer
    result = native(
        folder,
        lib,
        ms,
        "elliptic",
        100,
        drive,
        observer=watch,
        before_step=getattr(audit, "before_step", None),
        joint_start=True,
        initial_pose=start,
        preserve_chart=True,
    )
    t = np.array(result["trace"])
    if t[-1, 0] != 100:
        raise ValueError("early termination")
    a, b, c, k = np.array(rows).T
    stats = {}
    if equilibrium is not None:
        stats.update(mode=equilibrium, replay=drive.replay, **drive.summary[-1])
        worst = max(
            drive.axes,
            key=lambda x: (
                abs(x["residual_Nm"]) if x["count"] == len(drive.activation) else -1
            ),
        )
        stats.update(axis=worst["name"], axis_error=worst["residual_Nm"])
    return dict(
        **stats,
        angle_deg=deg,
        source_only=int(source),
        ms=ms,
        child_rot_Nms=a.sum() * ms / 1000,
        child_slide_Ns=b.sum() * ms / 1000,
        master_Nms=c.sum() * ms / 1000,
        final_deg=k[-1],
        end_z_mm=t[-1, 1],
        max_curve_deg=max(t[:, 3]),
        max_curve_mm=max(t[:, 4]),
        max_muscle_N=max(t[:, 6]),
    ), np.array(result["qpos"])


if __name__ == "__main__":
    folder, lib, dst, ms = (
        Path(sys.argv[1]),
        sys.argv[2],
        Path(sys.argv[3]),
        float(sys.argv[4]),
    )
    rows = []
    pitch = "--pitch" in sys.argv
    prefix = "pitch_" if pitch else "native_"
    for deg in (46, 62, 90):
        try:
            a, x = probe(folder, lib, ms, deg, False, pitch)
            b, y = probe(folder, lib, ms, deg, True, pitch)
        except RuntimeError as err:
            if str(err) != "COM outside contact hull":
                raise
            save(
                dst,
                prefix + str(ms) + "_reject_" + str(deg),
                [dict(deg=deg, ms=ms, rejected=str(err))],
            )
            continue
        np.testing.assert_array_equal(x[0], y[0])
        for r in (a, b):
            r.update(
                root_delta_mm=1000 * np.linalg.norm(x[:, :3] - y[:, :3], axis=1).max()
            )
            rows.append(r)
        save(dst, prefix + str(ms), rows)
