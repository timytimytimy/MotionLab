"""Bilateral body proportions and the free-standing reset for the 354-muscle task.

Only the uncompiled anatomy and the state at reset change. Muscle forces, joint
limits, coupling polynomials, contact laws, actuator dynamics and gravity are
inherited from the donor. These are synthetic proportions, not measured subjects.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from motionlab.body.physics import body_spec, compile_body, mj, model, project, recruit, retarget


@dataclass(frozen=True)
class Shape:
    femur: float = 1.0
    tibia: float = 1.0
    lumbar: float = 1.0

    def __post_init__(self):
        if not all(np.isfinite(k) and k > 0 for k in self.values()):
            raise ValueError("Nonpositive body dimension")

    def values(self):
        return self.femur, self.tibia, self.lumbar


def stretch(spec, name, factor):
    """Constant density affine stretch along a segment's anatomical long axis."""
    if factor == 1.0:
        return
    body = spec.body(name)
    S = np.diag([1.0, factor, 1.0])
    R = Rotation.from_quat(np.roll(body.iquat, -1)).as_matrix()
    inertia = R @ np.diag(body.inertia) @ R.T
    moment = 0.5 * np.trace(inertia) * np.eye(3) - inertia
    # The second moments transform covariantly and density stays constant.
    scaled = factor * S @ moment @ S.T
    principal, axes = np.linalg.eigh(np.trace(scaled) * np.eye(3) - scaled)
    if principal.min() <= 0:
        raise ValueError("Degenerate inertia")
    axes[:, 0] *= np.sign(np.linalg.det(axes))
    body.iquat = np.roll(Rotation.from_matrix(axes).as_quat(), 1)
    body.inertia = principal
    body.mass *= factor
    body.ipos[1] *= factor
    for joint in body.joints:
        joint.pos[1] *= factor
    for site in body.sites:
        site.pos[1] *= factor
    for geom in body.geoms:
        if np.isfinite(geom.fromto[0]):
            geom.fromto[1::3] *= factor
        else:
            geom.pos[1] *= factor
        if geom.meshname:
            if not np.allclose(geom.quat, [1, 0, 0, 0]) or geom.frame is not None:
                raise ValueError("Unexpected segment mesh orientation")
            spec.mesh(geom.meshname).scale[1] *= factor


def neutral(m):
    d = mj.MjData(m)
    project(m, d)
    return d.actuator_length.copy()


@lru_cache(maxsize=1)
def stock_lengths():
    return neutral(model())


def resize(spec, shape):
    """Resize an uncompiled bilateral anatomy, retaining the same segment template."""
    for side in "rl":
        f, t, a, p = [
            f"{part}_{side}" for part in ("femur", "tibia", "talus", "patella")
        ]
        # Move the patellar chain together with the knee origin. Its motion
        # relative to the knee and all native coupling coefficients are intact.
        dy = spec.body(t).pos[1] * (shape.femur - 1)
        for key in (t, p):
            spec.body(key).pos[1] += dy
        spec.body(a).pos[1] *= shape.tibia
        stretch(spec, f, shape.femur)
        stretch(spec, t, shape.tibia)
    for key in ["Abdomen", *(f"lumbar{i}" for i in range(1, 6))]:
        # Preserve the sacrum-L5 interface. Stretch the four lumbar links
        # above L5, not the distance from the pelvic origin to the first joint.
        if key != "lumbar5":
            spec.body(key).pos[1] *= shape.lumbar
        stretch(spec, key, shape.lumbar)


def build(shape=Shape()):
    if shape == Shape():
        return model()
    spec = body_spec()
    resize(spec, shape)
    m = compile_body(spec)
    # Keep the normalized muscle length at neutral unchanged. Maximum force is
    # explicit in all 354 actuators and is not adjusted during this operation.
    ratio = neutral(m) / stock_lengths()
    if (
        not np.all(np.isfinite(ratio) & (ratio > 0))
        or not (m.actuator_gainprm[:, 2] > 0).all()
    ):
        raise ValueError("Unexpected actuator scaling")
    m.actuator_lengthrange *= ratio[:, None]
    mj.mj_setConst(m, mj.MjData(m))
    return m


def standing(m, folder: Path, width_mm, *, pitch=15.0):
    """One offline Web IK and static recruitment. Never used during an episode."""
    if not np.isfinite(width_mm) or width_mm <= 0:
        raise ValueError("Expected a positive heel separation")
    q = retarget(m, folder, 60, width=width_mm / 1000, pitch=pitch, standing_only=True)["stand"]
    act, residual = recruit(m, q)
    d = mj.MjData(m)
    d.qpos[:] = q
    d.act[:] = act
    mj.mj_forward(m, d)
    actual = d.body("calcn_l").xpos - d.body("calcn_r").xpos
    if not np.isfinite(residual) or np.max(abs(actual * 1000 - [0, width_mm, 0])) > 0.5:
        raise ValueError("Standing heel positions differ from the requested stance")
    return {
        "stand": q,
        "activation": act,
        "width_mm": width_mm,
        "measured_mm": actual * 1000,
        "residual": residual,
        "mass_kg": m.body_mass.sum(),
    }
