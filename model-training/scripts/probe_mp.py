"""Independent, displacement-controlled intermediate phalanx indentation audit."""

import hashlib
import re
import subprocess
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from digit_inertia import change
from grip_jig import hand_spec
from native_report import save
from scipy.spatial.transform import Rotation

PDF = "9ca88d836d59fac488c4015d447181413be6428a74d4ea1e55b765fb47a120cf"


def reference(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != PDF:
        raise ValueError("unverified edition")
    text = subprocess.check_output(
        ["pdftotext", "-layout", str(path.resolve()), "-"], text=True
    )
    table = text.split("Mean (SD) of displacement (mm) by force for each point")[1]
    rows = re.findall(r"(?m)^[ \t]*(1[1-4])\s+((?:\d+\.\d+\(\d+\.\d+\)\s*){6})$", table)
    if [k for k, _ in rows] != list(map(str, range(11, 15))):
        raise ValueError("appendix layout")
    a = np.array([[float(x) for x in re.findall(r"(\d+\.\d+)\(", s)] for _, s in rows])
    if not (np.diff(a) > 0).all():
        raise ValueError("nonmonotone")
    return a


def fixture(geo, rot):
    s = hand_spec("r", True, wrist=True)
    b = s.worldbody.add_body(name="probe", mocap=True)
    b.add_geom(
        name="tip",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        size=[0.0019, 0.02, 0],
        contype=0,
        conaffinity=5,
    )
    m = s.compile()
    m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    change(m, geo, rot)
    return m


def reaction(m, k, depth, *, observe=None):
    if not np.isfinite(depth) or depth <= 0:
        raise ValueError("depth")
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    tip = m.geom("tip").id
    (pad,) = np.flatnonzero(
        (m.geom_bodyid == m.body(f"{k}midph_r").id) & (m.geom_contype != 0)
    )
    axis = d.geom_xmat[pad].reshape(3, 3)[:, 2].copy()
    center = d.geom_xpos[pad].copy()
    j = d.joint(f"mcp{k}_flexion_r")
    n = np.cross(j.xaxis, center - j.xanchor)
    n -= axis * (axis @ n)
    n /= np.linalg.norm(n)
    d.mocap_quat[0] = np.roll(
        Rotation.from_matrix(np.column_stack([axis, np.cross(n, axis), n])).as_quat(), 1
    )
    d.mocap_pos[0] = center + n * (m.geom_size[pad, 0] + 0.02 - depth / 1000)
    d.qacc[:] = 0
    mj.mj_inverse(m, d)
    force = 0.0
    distances = []
    for i, c in enumerate(d.contact):
        if tip not in c.geom:
            continue
        if pad not in c.geom or c.efc_address < 0:
            raise ValueError((k, depth, c.geom))
        if observe is not None:
            observe(d,i)
        f = np.empty(6)
        mj.mj_contactForce(m, d, i, f)
        force += (1 if c.geom[1] == tip else -1) * (f[:3] @ c.frame.reshape(3, 3) @ n)
        distances.append(-1000 * c.dist)
    if len(distances) != 1 or not np.isfinite(force) or force <= 0:
        raise ValueError("probe contact")
    np.testing.assert_allclose(distances, [depth], atol=1e-5, rtol=0)
    return force


def audit(x):
    for geo, rot, tag in [
        (False, True, "host"),
        (False, False, "no_rotor"),
        (True, True, "shape"),
        (True, False, "both"),
    ]:
        m = fixture(geo, rot)
        for k, row in enumerate(x, 2):
            f = np.array([reaction(m, k, a) for a in row])
            delta = np.diff(f)
            if np.any(delta <= 0):
                raise ValueError("nonmonotone response")
            yield {
                "mode": tag,
                "digit": k,
                "first_N": f[0],
                "last_N": f[-1],
                "rmse_N": np.mean((f - np.arange(1, 7)) ** 2) ** 0.5,
                "span_N": f[-1] - f[0],
                "step_rmse_N": np.mean((delta - 1) ** 2) ** 0.5,
                "first_step_fraction": delta[0] / delta.sum(),
                "last_step_fraction": delta[-1] / delta.sum(),
                "curvature_ratio": (delta[-1] / delta[0]),
            }


if __name__ == "__main__":
    save(Path(sys.argv[2]), "probe", list(audit(reference(Path(sys.argv[1])))))
