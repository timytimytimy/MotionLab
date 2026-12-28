"""Bind demonstration files to a physical body and a verified complete movement."""

import hashlib
import json

import numpy as np

from motionlab.body.anatomy import key, measurements, stand_state
from motionlab.data.artifacts import store
from motionlab.evaluation import cycles
from motionlab.body.physics import mj
from motionlab.body.subjects import Shape, build


def provenance(m):
    digest = hashlib.sha256()
    for name in (
        "body_pos",
        "body_mass",
        "body_ipos",
        "body_inertia",
        "body_iquat",
        "site_pos",
        "geom_pos",
        "geom_size",
        "geom_friction",
        "eq_data",
        "jnt_range",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_lengthrange",
        "actuator_dynprm",
        "actuator_ctrlrange",
        "wrap_prm",
    ):
        digest.update(getattr(m, name).tobytes())
    return digest.hexdigest()


def attach(m, folder, start, shape, width):
    x = stand_state(m, start)
    c = measurements(m, x)
    if abs(c[0] * 1000 - width) > 0.5:
        raise ValueError("Claimed stance does not match heel geometry")
    data = {
        "key": key(width, shape),
        "width": width,
        "shape": list(shape.values()),
        "measure": c.tolist(),
        "mujoco": mj.__version__,
        "physics": provenance(m),
        "mass": m.body_mass.sum(),
        "initial": hashlib.sha256(x.tobytes()).hexdigest(),
    }
    subject = folder / "subject.json"
    if subject.exists():
        old = json.loads(subject.read_text())
        mismatch = [k for k, v in data.items() if old.get(k) != v]
        if mismatch:
            raise ValueError(f"{folder} subject mismatch in {mismatch}")
    else:
        np.savez_compressed(
            folder / "initial.npz", stand=start["stand"], activation=start["activation"]
        )
        store(subject, data)
    return x


def subject(folder, cache):
    spec = json.loads((folder / "subject.json").read_text())
    shape = Shape(*spec["shape"])
    if shape not in cache:
        cache[shape] = build(shape)
    m = cache[shape]
    with np.load(folder / "initial.npz", allow_pickle=False) as start:
        x = attach(m, folder, start, shape, spec["width"])
    return m, x, spec


def admitted(m, run, goal, block):
    period = int(run["period"])
    if (
        not all(np.isfinite(a).all() for a in run.values())
        or period <= 50
        or run["u"].shape != (period, m.nu)
        or len(run["states"]) != period + 1
        or len(run["metrics"]) != period
        or np.min(run["u"]) < 0
        or np.max(run["u"]) > 1
    ):
        raise ValueError("Expected one complete muscle rollout")
    (row,) = cycles(m, run, goal)
    if not row["pass"] or not row["hips_below_knees"]:
        raise ValueError("Failed demonstrations are never excitation labels")
    steps = np.arange(0, period, block)
    sequence = run["u"][steps]
    if not np.array_equal(np.repeat(sequence, block, axis=0)[:period], run["u"]):
        raise ValueError("Changing excitation inside a decision interval")
    return (measurements(m, run["states"][0]), run["states"][steps], sequence)
