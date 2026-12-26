"""Private CPU checkpoint at completed 100 Hz boundaries only. No raw data in git."""

import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as osim

FLAG = mj.mjtState.mjSTATE_INTEGRATION


def identity(m, live):
    h = hashlib.sha256()
    h.update(
        json.dumps(
            [
                1,
                mj.__version__,
                osim.GetVersion(),
                live.names,
                live.method,
                live.fiber_start,
                live.windows,
                m.opt.timestep,
                m.opt.cone,
                m.opt.disableflags,
                m.opt.iterations,
                m.opt.integrator,
            ]
        ).encode()
    )
    for key in (
        "body_mass",
        "body_inertia",
        "body_pos",
        "body_quat",
        "geom_size",
        "geom_friction",
        "geom_solref",
        "geom_solimp",
        "dof_armature",
        "jnt_pos",
        "jnt_range",
        "jnt_axis",
        "jnt_limited",
        "eq_obj1id",
        "eq_obj2id",
        "actuator_gainprm",
        "actuator_dynprm",
    ):
        h.update(getattr(m, key).tobytes())
    for file in (
        Path(live.library),
        Path(live.joint.folder) / "shoulder.osim",
        Path(live.joint.folder) / "mob7.osim",
        Path(live.joint.folder) / "M416C-SRC/case.bin",
    ):
        with file.open("rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()


def checksum(record):
    return hashlib.sha256(
        json.dumps(
            record, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def snapshot(live, clock):
    k, d, state = live.boundary
    m = d.model
    if (
        not k
        or k % live.repeat
        or k != clock.steps
        or clock.pending
        or clock.reason
        or k >= live.repeat * live.windows
    ):
        raise ValueError("not a resumable boundary")
    raw = np.empty(mj.mj_stateSize(m, FLAG))
    mj.mj_getState(m, d, raw, FLAG)
    data = {
        "model": identity(m, live),
        "step": k,
        "integration": raw.tolist(),
        "fiber": state.tolist(),
        "act": live.drive.history[-1].tolist(),
        "shoulders": [b.state.getY().to_numpy().tolist() for _, b in live.joint.banks],
        "start": {s: p.tolist() for s, p in clock.start.items()},
        "rows": [dict(r) for r in clock.rows],
        "diag": clock.last.copy(),
    }
    if getattr(live, "reduced_knees", False):
        data["knee_velocity_solve"] = live.knee.last.tolist()
    if getattr(clock, "full_domain", False):
        data["joint_check"] = "limited-1e-8-v1"
    return {"data": data, "checksum": checksum(data)}


def restore(live, ex, d, clock):
    m = ex.m
    data = live.resume["data"]
    if checksum(data) != live.resume["checksum"] or identity(m, live) != data["model"]:
        raise ValueError("checkpoint/config mismatch")
    strict = getattr(clock, "full_domain", False)
    if data.get("joint_check") != ("limited-1e-8-v1" if strict else None):
        raise ValueError("joint range check mismatch")
    k = data["step"]
    if type(k) is not int or not 0 < k < live.repeat * live.windows or k % live.repeat:
        raise ValueError("step")

    def vec(x, n):
        v = np.asarray(x, float)
        if v.shape != (n,) or not np.isfinite(v).all():
            raise ValueError("state vector")
        return v

    reduced = getattr(live, "reduced_knees", False)
    if reduced != ("knee_velocity_solve" in data):
        raise ValueError("knee integrator mismatch")
    if reduced:
        live.knee.last = vec(data["knee_velocity_solve"], len(live.knee.keep))
    raw = vec(data["integration"], mj.mj_stateSize(m, FLAG))
    mj.mj_setState(m, d, raw, FLAG)
    if strict:
        from trc_ranges import violations

        if list(violations(m, d.qpos)):
            raise ValueError("checkpoint joint range")
    if abs(d.time - k * m.opt.timestep) > 1e-10:
        raise ValueError("time")
    for (_, bank), values in zip(live.joint.banks, data["shoulders"], strict=True):
        y = vec(values, bank.state.getNY())
        v = osim.Vector(len(y), 0.0)
        for i, t in enumerate(y):
            v.set(i, float(t))
        bank.state.setY(v)
        bank.model.realizeDynamics(bank.state)
    act = vec(data["act"], len(live.names))
    if np.any((act < 0) | (act > 1)):
        raise ValueError("excitation")
    np.testing.assert_array_equal(
        [a.getActivation(s) for a, s in live.drive.parts], act[416:]
    )
    live.drive.history = [act.copy()]
    live.drive.base.history = [act[:416].copy()]
    live.drive.base.tick = k * live.subcycles
    clock.configure(m)
    clock.steps = k
    clock.start = {s: vec(data["start"][s], 2) for s in "rl"}
    clock.rows = [dict(r) for r in data["rows"]]
    clock.finish(k // live.repeat)
    clock.last = dict(data["diag"])
    clock.last["center_depth_m"] = tuple(clock.last["center_depth_m"])
    clock.clear()
    # At resume the last interval has already closed. Rebuild the boundary-only guard.
    q = {n: d.joint(n).qpos[0] / a for n, a in clock.f.items()}
    for n, a in q.items():
        lo, hi = clock.bounds[n]
        clock.margin = min(clock.margin, a - lo, hi - a)
    for n, (master, scale) in clock.dep.items():
        clock.residual = max(
            clock.residual, abs(d.joint(n).qpos[0] - q[master] * scale)
        )
    if clock.margin < 0:
        raise ValueError("domain")
    live.resume = None
    return k, vec(data["fiber"], 416), act[:416].copy()
