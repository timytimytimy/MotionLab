"""Fit a native lifters model to a single personalBody Web subject, before reset."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

KEY = "MOTIONLAB_WEB_BODY"


def load(path):
    stat = Path(path).stat()
    return _load(path, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=32)
def _load(path, mtime, size):
    data = json.loads(Path(path).read_text())
    if "clips" in data:
        (c,) = data["clips"]
        data = c["subject"]
    validate(data)
    return data


def validate(data):
    if data["engine"] != "src/human/personal.js" or data["extrapolated"]:
        raise ValueError("unverified Web dimensions")
    for k in ("upper", "lower", "shoulder", "h"):
        if data["scale"][k] != 1:
            raise ValueError("unsupported scaling " + k)
    if set(data["actual"]) != {"hipWidth", "femur", "tibia", "hipToNeck"} or not all(
        np.isfinite(v) and v > 0
        for v in [*data["actual"].values(), *data["mass"].values()]
    ):
        raise ValueError("invalid anatomical data")


def subject():
    p = os.getenv(KEY)
    return load(p) if p else None


def tag(s):
    if not s:
        return ""
    return (
        "-web4-"
        + hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()[:16]
    )


def measure(m, d):
    def pos(n):
        return d.body(n).xpos

    hip = (pos("femur_r") + pos("femur_l")) / 2
    y = d.body("pelvis").xmat.reshape(3, 3)[:, 1]

    def dist(a, b):
        return float(np.linalg.norm(pos(a) - pos(b)))

    return dict(
        hipWidth=dist("femur_r", "femur_l"),
        hipToNeck=float(y @ (pos("cervical_spine") - hip)),
        **{
            k: dist(a + "_r", b + "_r")
            for k, a, b in [("femur", "femur", "tibia"), ("tibia", "tibia", "talus")]
        },
    )


def mass_group(n):
    name = n.split("_")[0]
    if "phant" in name:
        return None
    if name in ("sacrum", "pelvis", "Full Body"):
        return "pelvis"
    if name in ("femur", "tibia", "patella", "talus", "calcn", "toes"):
        return {"femur": "thigh", "tibia": "shin", "patella": "patella"}.get(
            name, "foot"
        )
    if n.endswith(("_l", "_r")):
        if name in ("clavicle", "scapula", "humerus"):
            return "upperArm"
        if name in ("radius", "ulna"):
            return "forearm"
        return "hand"
    return "trunk"


def transform(m, i, scale, factor):
    S = np.diag(scale)
    m.body_mass[i] *= factor
    if np.array_equal(scale, [1, 1, 1]):
        m.body_inertia[i] *= factor
        return
    m.body_ipos[i] *= scale
    R = Rotation.from_quat(np.roll(m.body_iquat[i], -1)).as_matrix()
    I = R @ np.diag(m.body_inertia[i]) @ R.T
    C = factor * S @ (0.5 * np.trace(I) * np.eye(3) - I) @ S.T
    w, V = np.linalg.eigh(np.trace(C) * np.eye(3) - C)
    if min(w) <= 0:
        raise ValueError("inertia")
    V[:, 0] *= np.sign(np.linalg.det(V))
    m.body_inertia[i] = w
    m.body_iquat[i] = np.roll(Rotation.from_matrix(V).as_quat(), 1)
    # Diagonalization can rotate or permute the principal axes. MuJoCo
    # compiled this shortcut before scaling and mj_setConst does not
    # recompute it. Use the explicit inertial transform for this body.
    m.body_sameframe[i] = mj.mjtSameFrame.mjSAMEFRAME_NONE
    m.site_pos[m.site_bodyid == i] *= scale
    m.geom_pos[m.geom_bodyid == i] *= scale
    for g in np.flatnonzero(
        (m.geom_bodyid == i) & (m.geom_type == mj.mjtGeom.mjGEOM_MESH)
    ):
        j = m.geom_dataid[g]
        if (
            m.geom_contype[g]
            or m.geom_conaffinity[g]
            or np.sum((m.geom_type == mj.mjtGeom.mjGEOM_MESH) & (m.geom_dataid == j))
            != 1
        ):
            raise ValueError("unsupported collision or shared mesh")
        Q = Rotation.from_quat(np.roll(m.geom_quat[g], -1)).as_matrix()
        normals = m.mesh_normal[
            m.mesh_normaladr[j] : m.mesh_normaladr[j] + m.mesh_normalnum[j]
        ]
        normals[:] = normals @ (Q.T @ np.diag(1 / np.array(scale)) @ Q)
        normals[:] /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        a = m.mesh_vertadr[j]
        m.mesh_vert[a : a + m.mesh_vertnum[j]] = m.mesh_vert[
            a : a + m.mesh_vertnum[j]
        ] @ (Q.T @ S @ Q)


def rebuild(ex):
    s = subject()
    m = ex.m
    d = mj.MjData(m)
    ex.forward(d, {})
    orig = measure(m, d)
    lengths = d.actuator_length.copy()
    target = s["actual"]
    scales = {}
    width = target["hipWidth"] / orig["hipWidth"]
    for n in ("pelvis", "sacrum"):
        scales[n] = [1, 1, width]
    for side in "rl":
        f, t, a, p = [n + "_" + side for n in ("femur", "tibia", "talus", "patella")]
        m.body(f).pos[2] *= width
        for name, parent, child in [("femur", f, t), ("tibia", t, a)]:
            v = d.body(parent).xmat.reshape(3, 3).T @ (
                d.body(child).xpos - d.body(parent).xpos
            )
            dy = -np.sqrt(target[name] ** 2 - v[0] ** 2 - v[2] ** 2) - v[1]
            scales[parent] = [1, 1 + dy / v[1], 1]
            m.body(child).pos[1] += dy
            # Translate the whole knee, preserving all tibia/patella spline excursions.
            if parent == f:
                m.body(p).pos[1] += dy
    lumbar = ["lumbar" + str(i) for i in range(1, 6)]
    span = d.body("pelvis").xmat.reshape(3, 3)[:, 1] @ (
        d.body("lumbar1").xpos - d.body("sacrum").xpos
    )
    k = 1 + (target["hipToNeck"] - orig["hipToNeck"]) / span
    if not k > 0:
        raise ValueError("lumbar span")
    for n in lumbar + ["Abdomen"]:
        m.body(n).pos[:] *= k
        scales[n] = [1, k, 1]
    groups = {}
    for i in range(1, m.nbody):
        g = mass_group(m.body(i).name)
        if g:
            groups.setdefault(g, []).append(i)
    for g, ids in groups.items():
        factor = (
            s["mass"][g]
            * (2 if g not in ("trunk", "pelvis") else 1)
            / sum(m.body_mass[ids])
        )
        for i in ids:
            transform(m, i, scales.get(m.body(i).name, [1, 1, 1]), factor)
    # A scaled pelvis moves the donor via-side cue across the cylinder axis.
    # As for glmax2, solve the shortest tangent around the original cylinder.
    # Keep every attachment, guide and wrap surface.
    for side in "rl":
        t = m.actuator("glmax3_" + side).trnid[0]
        j = m.tendon_adr[t] + 2
        if m.wrap_type[j] != mj.mjtWrap.mjWRAP_CYLINDER:
            raise ValueError("unexpected glute wrap")
        m.wrap_prm[j] = -1
    mj.mj_setConst(m, d)
    ex.forward(d, {})
    actual = measure(m, d)
    for n, x in actual.items():
        np.testing.assert_allclose(x, target[n], atol=1e-8)
    for name, parent, child in (
        ("femur", "femur_l", "tibia_l"),
        ("tibia", "tibia_l", "talus_l"),
    ):
        np.testing.assert_allclose(
            np.linalg.norm(d.body(parent).xpos - d.body(child).xpos),
            target[name],
            atol=1e-8,
        )
    ex.web_ratio = d.actuator_length / lengths
    if not np.all(np.isfinite(ex.web_ratio) & (ex.web_ratio > 0)):
        raise ValueError("path lengths")
    ex.web_measure = actual
    # A correct local derivative alone cannot detect switching wrap branches.
    ids = [m.actuator(f"glmax3_{side}").id for side in "rl"]
    sample = []
    for angle in np.deg2rad([0, 5, 10]):
        for side in "rl":
            d.joint("hip_flexion_" + side).qpos[0] = angle
        mj.mj_step1(m, d)
        sample.append(d.actuator_length[ids])
    if not np.all(np.abs(np.diff(sample, axis=0)) < 0.02):
        raise ValueError("discontinuous glute path near neutral")


def fibers(case, ratio):
    for index, key in [(1, "lopt"), (2, "lslack"), (7, "pen_h"), (8, "lce_min")]:
        if case.ft[index] != case.t[key].ctypes.data:
            raise ValueError("fiber table layout changed")
        case.t[key] = np.ascontiguousarray(case.t[key] * ratio)
        case.ft[index] = case.t[key].ctypes.data


def write_controls(ex, target, out):
    """Isolate one change to the physical reset. Never use as training data."""
    source = load(target)
    m = ex.m
    d = mj.MjData(m)
    ex.forward(d, {})
    dims = measure(m, d)
    mass = {}
    for i in range(1, m.nbody):
        k = mass_group(m.body(i).name)
        if k:
            sides = 1 if k in ("trunk", "pelvis") else 2
            mass[k] = mass.get(k, 0) + m.body_mass[i] / sides
    mass["kg"] = m.body_mass.sum()
    mass["arms"] = sum(2 * mass[k] for k in ("upperArm", "forearm", "hand"))
    for name in ("same", "mass", *dims):
        actual = dims.copy()
        if name in dims:
            actual[name] = source["actual"][name]
        control = dict(
            source,
            actual=actual,
            mass=source["mass"] if name == "mass" else mass,
            ablation=name,
        )
        (out / (name + ".json")).write_text(json.dumps(control))


def record(e):
    s = subject()
    if not s:
        return {}
    ex = e.session.cache["reset"][1]
    kg = e.m.body_mass.sum()
    np.testing.assert_allclose(kg, s["mass"]["kg"], atol=1e-7)
    return {
        "web_subject": json.dumps(s, sort_keys=True),
        "web_measured": json.dumps(ex.web_measure),
        "web_kg": kg,
        "web_ratio": ex.web_ratio,
    }


def verified_subject(d):
    """Validate the emitted FK and mass against the original Web export."""
    s = json.loads(str(d["web_subject"]))
    measured = json.loads(str(d["web_measured"]))
    validate(s)
    if not str(d["knee_model"]).endswith(tag(s)):
        raise ValueError("bad subject identity")
    if set(measured) != {"femur", "tibia", "hipWidth", "hipToNeck"} or any(
        not np.isclose(measured[k], s["actual"][k], rtol=0, atol=1e-8) for k in measured
    ):
        raise ValueError("FK mismatch")
    if not np.isclose(float(d["web_kg"]), s["mass"]["kg"], rtol=0, atol=1e-7):
        raise ValueError("mass mismatch")
    return s
