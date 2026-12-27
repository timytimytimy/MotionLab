"""Opt-in host chart from the pinned OpenSim 2023 donor, native and tensor backends."""

import os
import xml.etree.ElementTree as ET
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as osim
from scipy.spatial.transform import Rotation

MONO = ("vasint", "vasmed", "vaslat", "bfsh")


# Experimental athlete profile. See handbook/squat-athlete.md for measurement frames.
ATHLETE_MAX_DEG = {"hip_flexion": 135, "ankle_angle": 33}


# Highest reported side/subgroup means, not individual maxima.
# Weight-bearing foot angle includes motion distal to the talocrural joint.
LIFTER_MAX_DEG = {
    **ATHLETE_MAX_DEG,
    "ankle_angle": round(42.7 * 0.918, 1),
    "hip_rotation": 46.4,
}
LIFTER_EXTERNAL_DEG = 53.6


def athlete_axes():
    return (
        LIFTER_MAX_DEG
        if os.getenv("MOTIONLAB_ATHLETE_ROM") == "lifters"
        else ATHLETE_MAX_DEG
    )


def athlete_rom():
    flag = os.getenv("MOTIONLAB_ATHLETE_ROM", "0")
    if flag not in ("0", "1", "lifters"):
        raise ValueError("expected MOTIONLAB_ATHLETE_ROM=0, 1 or lifters")
    if flag != "0" and not (
        os.getenv("MOTIONLAB_GLUTE_WRAP") and os.getenv("MOTIONLAB_KNEE_2023")
    ):
        raise ValueError("athlete profile requires the wrapped high-knee model")
    return flag != "0"


def model_id():
    if (
        os.getenv("MOTIONLAB_WEB_BODY")
        and os.getenv("MOTIONLAB_ATHLETE_ROM") != "lifters"
    ):
        raise ValueError("Web proportions require lifters physics")
    if athlete_rom():
        if os.getenv("MOTIONLAB_ATHLETE_ROM") == "lifters":
            from web_body import subject, tag

            return "lai140-glmax2-lifters-v1" + tag(subject())
        return "lai140-glmax2-athlete135-33-v2"
    if os.getenv("MOTIONLAB_GLUTE_WRAP"):
        if not os.getenv("MOTIONLAB_KNEE_2023"):
            raise ValueError("requires high knee")
        return "lai140-glmax2-v1"
    return "lai140-v2" if os.getenv("MOTIONLAB_KNEE_2023") else "legacy"


@lru_cache(maxsize=1)
def donor(path):
    from body_cpu import digest
    from knee_flexion import LAI, KneeSource

    if digest(path) != LAI:
        raise ValueError("wrong high-flexion model")
    osim.Logger.setLevelString("error")
    src = KneeSource(path)
    tree = ET.parse(path)
    result = {}
    for side in "rl":
        k = src.coords.get("knee_angle_" + side)
        grid = np.linspace(k.getRangeMin(), k.getRangeMax(), 141)
        frames = []
        muscles = [src.model.getMuscles().get(n + "_" + side) for n in MONO]
        lengths = []
        for a in grid:
            src.set_pose(side, a, 0, 0)
            frames.append(src.segments(side))
            lengths.append([a.getLength(src.state) for a in muscles])
        j = tree.find(f".//CustomJoint[@name='walker_knee_{side}']")
        curves = {"lengths": np.array(lengths)}
        for n in ("rotation2", "rotation3"):
            coeff = np.fromstring(
                j.findtext(f".//TransformAxis[@name='{n}']//coefficients"), sep=" "
            )
            curves[n] = np.polyval(coeff, grid) * (
                -1 if n == "rotation3" and side == "l" else 1
            )
        result[side] = (grid, frames, curves)
    return result


def arc(points):
    # Continue the last 20 degrees along a local circle at the terminal tangent.
    p = points[-21:]
    center = np.linalg.lstsq(
        2 * (p - p[-1]), (p * p).sum(1) - p[-1] @ p[-1], rcond=None
    )[0]
    radius = p[-1] - center
    step = np.arctan2(
        np.linalg.det(np.stack((p[-2] - center, radius))), (p[-2] - center) @ radius
    )
    t = step * np.arange(1, 21)
    return (
        center
        + np.outer(np.cos(t), radius)
        + np.outer(np.sin(t), [-radius[1], radius[0]])
    )


def athlete_limits(m, side):
    # Keep both brim spheres. Asymmetric side sites select the long arc at
    # high flexion on the right. Use MuJoCo's shortest exterior path instead.
    tendon = m.tendon("iliacus_" + side + "_tendon").id
    wrap = m.tendon_adr[tendon] + 2
    if (
        m.tendon_num[tendon] != 5
        or m.wrap_type[wrap] != mj.mjtWrap.mjWRAP_SPHERE
        or m.wrap_objid[wrap] != m.geom("IL_at_brim_" + side + "_wrap").id
    ):
        raise ValueError("unexpected iliacus path")
    m.wrap_prm[wrap] = -1
    for axis, upper in athlete_axes().items():
        joint = m.joint(axis + "_" + side)
        if not joint.limited[0]:
            raise ValueError("expected limited athlete joint")
        joint.range[1] = np.deg2rad(upper)
        if axis == "hip_rotation":
            joint.range[0] = -np.deg2rad(LIFTER_EXTERNAL_DEG)


# One-factor sensitivity test. Move the sockets in the pelvis frame,
# preserving limb geometry, masses, tissue anchors and muscle properties.
HIP_SPACING = ContextVar("hip_spacing", default=100)


def install(ex, path):
    m = ex.m
    for side, (grid, frames, base) in donor(Path(path)).items():
        if HIP_SPACING.get() != 100:
            if model_id() != "lai140-glmax2-lifters-v1" or HIP_SPACING.get() not in (
                95,
                105,
            ):
                raise ValueError("unregistered hip spacing test")
            femur = m.body("femur_" + side)
            if femur.parentid[0] != m.body("pelvis").id:
                raise ValueError("hip frame")
            femur.pos[2] *= HIP_SPACING.get() / 100
        if athlete_rom():
            athlete_limits(m, side)
        master = "knee_angle_" + side
        hinge = m.joint(master)
        hinge.range[:] = grid[[0, -1]]
        vals = base.copy()
        vals.pop("lengths")
        p = np.stack(
            [f["tibia"][0] + f["tibia"][1] @ hinge.pos - hinge.pos for f in frames]
        )
        origin = p.mean(0)
        _, _, axes = np.linalg.svd(p - origin, full_matrices=False)
        m.body("tibia_" + side).pos[:] = origin
        for i, name in enumerate(("translation1", "translation2")):
            m.joint("knee_angle_" + name + "_" + side).axis[:] = axes[i]
            vals[name] = (p - origin) @ axes[i]
        # The stock patella spline stops at 120 deg. Never use out-of-knot values.
        pat = (
            np.stack([f["patella"][0] for f in frames[:121]])
            - m.body("patella_" + side).pos
        )
        xy = np.vstack([pat[:, :2], arc(pat[:, :2])])
        vals["beta_translation1"], vals["beta_translation2"] = xy.T
        angle = Rotation.from_matrix(
            np.stack([f["patella"][1] for f in frames[:121]])
        ).as_rotvec()[:, 2]
        # Smoothly join the terminal slope to the in-vivo mean incremental ratio.
        t = np.arange(1, 21) / 20
        vals["beta_rotation1"] = np.r_[
            angle,
            angle[-1]
            + 20 * (angle[-1] - angle[-2]) * t * (1 - t) ** 2
            - np.deg2rad(0.66 * 20) * t * t * (2 - t),
        ]
        for name, values in vals.items():
            f = osim.SimmSpline()
            for x, y in zip(grid, values, strict=True):
                f.addPoint(float(x), float(y))
            ex.curves["knee_angle_" + name + "_" + side] = (master, f)
    if os.getenv("MOTIONLAB_WEB_BODY"):
        from web_body import rebuild

        rebuild(ex)
    mj.mj_setConst(m, mj.MjData(m))


def remap(m, curves, q):
    if model_id() == "legacy":
        return q
    q = q.copy()
    for n, (key, f) in curves.items():
        if n.startswith("knee_angle_"):
            q[m.joint(n).qposadr[0]] = f.calcValue(
                osim.Vector(1, float(q[m.joint(key).qposadr[0]]))
            )
    return q


# Male cohort squat means in Waterloo Table 4-1. Lumped normal compression
# between two material points, not a target angle, assistance or fitted torque.
RADIUS = 0.139
ONSET = 135.5
PEAK = 146.1


def scale(angle):
    return 2 * RADIUS * np.cos(np.deg2rad(angle) / 2)


def hertz(compression, mass):
    if compression <= 0:
        return 0.0, 0.0
    force = mass * (compression / (scale(ONSET) - scale(PEAK))) ** 1.5
    return force, 0.4 * force * compression


class Tissue:
    def __init__(self, m, curves):
        self.pairs = []
        self.history = []
        z = mj.MjData(m)
        for side in "rl":
            j = m.joint("knee_angle_" + side)
            fem = m.body("femur_" + side).id
            tib = m.body("tibia_" + side).id

            def set_angle(angle, j=j):
                z.qpos[j.qposadr[0]] = np.deg2rad(angle)
                for i, _, k, _, fn in curves:
                    z.qpos[i] = fn.calcValue(osim.Vector(1, float(z.qpos[k])))
                mj.mj_kinematics(m, z)

            set_angle(0)
            point = z.xmat[fem].reshape(3, 3).T @ (z.xpos[tib] - z.xpos[fem]) + [
                0,
                RADIUS,
                0,
            ]
            set_angle(ONSET)
            a, b = self.anchors(z, fem, tib, point)
            self.pairs.append((fem, tib, point, np.linalg.norm(a - b), j.qposadr[0]))
        self.mass = m.body_mass.sum()

    @staticmethod
    def anchors(d, fem, tib, point):
        return d.xpos[fem] + d.xmat[fem].reshape(3, 3) @ point, d.xpos[
            tib
        ] - RADIUS * d.xmat[tib].reshape(3, 3)[:, 1]

    def apply(self, m, d, record=False):
        tau = np.zeros(m.nv)
        values = []
        for fem, tib, point, radius, k in self.pairs:
            a, b = self.anchors(d, fem, tib, point)
            length = np.linalg.norm(a - b)
            force, energy = hertz(radius - length, self.mass)
            values.extend((force, energy))
            if force:
                v = (a - b) * (force / length)
                mj.mj_applyFT(m, d, v, np.zeros(3), a, fem, tau)
                mj.mj_applyFT(m, d, -v, np.zeros(3), b, tib, tau)
        if np.max(np.abs(tau[:6])) > 1e-9:
            raise ValueError("non-internal tissue load")
        if record:
            self.history.append((*values, float(tau @ d.qvel)))
        return tau


@lru_cache(maxsize=1)
def original():
    from exact_joints import Exact

    return Exact(Path(os.environ["TSM_DIR"]), free_shoulders="chart").m


def stance(m, curves, q):
    """Retarget only the reset. Preserve both legacy foot frames and horizontal COM."""
    from scipy.optimize import least_squares
    from squat_stance import LEG

    if model_id() == "legacy":
        return q

    def read(model, x):
        d = mj.MjData(model)
        d.qpos[:] = x
        mj.mj_kinematics(model, d)
        mj.mj_comPos(model, d)
        return np.concatenate(
            [
                d.subtree_com[1, :2],
                *[
                    np.r_[d.body("calcn_" + s).xpos, 0.15 * d.body("calcn_" + s).xmat]
                    for s in "rl"
                ],
            ]
        )

    target = read(original(), q)
    joints = [m.joint(n + "_" + side) for side in "rl" for n in LEG]
    idx = [0, 1, 2] + [j.qposadr[0] for j in joints]
    x0 = q[idx].copy()

    def pose(x):
        a = q.copy()
        a[idx] = x
        return remap(m, curves, a)

    def loss(x):
        return np.r_[read(m, pose(x)) - target, 1e-4 * (x - x0)]

    sol = least_squares(
        loss,
        x0,
        bounds=np.array([[-np.inf, np.inf]] * 3 + [j.range for j in joints]).T,
        gtol=1e-12,
    )
    if np.max(np.abs(sol.fun[: -len(x0)])) > 1e-6:
        raise ValueError("stance registration")
    return pose(sol.x)


def check_model(record):
    if ("qpos" in record or "hip_spacing_pct" in record) and int(
        record.get("hip_spacing_pct", 100)
    ) != HIP_SPACING.get():
        raise ValueError("different hip spacing")
    if str(record.get("knee_model", "legacy")) != model_id():
        raise ValueError("knee model mismatch")


def audit(folder, out):
    import csv
    from types import SimpleNamespace

    from exact_joints import Exact
    from joint_source import error, host, local
    from knee_flexion import MUSCLES
    from mechanics import arms
    from native_contact import wrist
    from source_envelope import install as ranges
    from trc_reduced import Knee

    ex = Exact(folder, free_shoulders="chart", probe_hook=wrist)
    ranges(ex)
    m = ex.m
    d = mj.MjData(m)
    paths = Paths(ex)
    tissue = Knee(SimpleNamespace(m=m, ex=ex), "knees").tissue
    writer = None
    with out.open("w") as f:
        for side, (grid, frames, _) in donor(
            Path(os.environ["MOTIONLAB_KNEE_2023"])
        ).items():
            key = "knee_angle_" + side
            idx = [m.actuator(n + "_" + side).id for n in MUSCLES]

            def point(q, key=key, idx=idx):
                B = ex.forward(
                    d,
                    {
                        key: q,
                        "hip_flexion_" + key[-1]: np.deg2rad(119),
                        "ankle_angle_" + key[-1]: np.deg2rad(30),
                    },
                )
                paths.apply(m, d)
                u = B[:, ex.names.index(key)]
                tau = tissue.apply(m, d, True)
                F, U = tissue.history[-1][(0 if key.endswith("r") else 2) :][:2]
                return (
                    d.actuator_length[idx].copy(),
                    U,
                    F,
                    tau @ u,
                    arms(m, d, u[:, None])[idx, 0],
                )

            for i, x in enumerate(grid):
                a, b = max(grid[0], x - 1e-6), min(grid[-1], x + 1e-6)
                la, ua, *_ = point(a)
                lb, ub, *_ = point(b)
                _, energy, force, moment, lever = point(x)
                tib, pat = [
                    error(
                        local(host(d, "femur_" + side), host(d, n + "_" + side)),
                        frames[i][n],
                    )
                    for n in ("tibia", "patella")
                ]
                row = {
                    "side": side,
                    "deg": i,
                    "tibia_mm": tib[0],
                    "tibia_deg": tib[1],
                    "patella_mm": pat[0],
                    "patella_deg": pat[1],
                    "force_N": force,
                    "energy_J": energy,
                    "moment_Nm": moment,
                    "energy_error_Nm": abs(moment + (ub - ua) / (b - a)),
                    "arm_error_mm": 1000 * np.max(abs(lever + (lb - la) / (b - a))),
                    **{n: 1000 * r for n, r in zip(MUSCLES, lever, strict=True)},
                }
                if writer is None:
                    writer = csv.DictWriter(f, list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)


class Paths:
    """Source monoarticular tendon excursion. Preserve the host neutral muscle length."""

    def __init__(self, ex):
        from scipy.interpolate import CubicSpline

        m = ex.m
        d = mj.MjData(m)
        ex.forward(d, {})
        self.routes = []
        for side, (grid, _, base) in donor(
            Path(os.environ["MOTIONLAB_KNEE_2023"])
        ).items():
            ids = np.array([m.actuator(n + "_" + side).id for n in MONO])
            length = base["lengths"]
            curve = CubicSpline(
                grid,
                length - length[0] + d.actuator_length[ids],
                axis=0,
                extrapolate=False,
            )
            j = m.joint("knee_angle_" + side)
            self.routes.append((ids, j.qposadr[0], j.dofadr[0], curve))

    def apply(self, m, d):
        for ids, q, v, curve in self.routes:
            x = d.qpos[q]
            if x < curve.x[0] or x > curve.x[-1]:
                raise ValueError("knee outside muscle chart")
            g = curve(x, 1)
            d.actuator_length[ids] = curve(x)
            d.actuator_velocity[ids] = g * d.qvel[v]
            for i, a in zip(ids, g, strict=True):
                start = d.moment_rowadr[i]
                window = slice(start, start + d.moment_rownnz[i])
                cols = d.moment_colind[window]
                if v not in cols:
                    raise ValueError("missing knee path")
                d.actuator_moment[window] = a * (cols == v)


if __name__ == "__main__":
    import sys

    audit(Path(os.environ["TSM_DIR"]), Path(sys.argv[1]))
