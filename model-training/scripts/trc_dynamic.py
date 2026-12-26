"""Experimental native contact with the donor's compliant muscles and 428 fixed activations."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from native_contact import arms, tangent
from native_report import save
from trc_balance import foot_loads
from trc_defaults import lumbar
from trc_ranges import violations
from trc_rig import FRAMES, Rig, family, mapping


class Spine:
    def __init__(self, r, direct=False):
        self.direct = direct
        self.o = o = lumbar(r.folder)
        self.base = o.initSystem()
        self.muscles = [
            os.Thelen2003Muscle.safeDownCast(a)
            for a in o.getMuscles()
            if family(a.getName()) in ("IL_R", "LTpT_R", "LTpT_T")
        ]
        self.cs = [
            o.getCoordinateSet().get(n)
            for k, n in mapping("torso")[1].items()
            if k != "Abs_r3"
        ]
        self.idx = r.dofs
        self.qidx = r.m.jnt_qposadr[r.m.dof_jntid[self.idx]]
        if len(self.muscles) != 40 or len(self.cs) != 18:
            raise ValueError("spine")

    def position(self, d):
        for c, x, v in zip(self.cs, d.qpos[self.qidx], d.qvel[self.idx], strict=True):
            if not c.getRangeMin() <= x <= c.getRangeMax():
                raise ValueError(("donor domain", c.getName(), x))
            c.setValue(self.s, float(x), False)
            c.setSpeedValue(self.s, float(v))

    def start(self, d, act):
        self.step_count = 0
        self.s = os.State(self.base)
        self.position(d)
        for a, u in zip(self.muscles, act, strict=True):
            a.setActivation(self.s, float(u))
        self.o.equilibrateMuscles(self.s)
        self.o.realizeDynamics(self.s)
        return np.array([a.getTendonForce(self.s) for a in self.muscles])

    def step(self, d, h):
        self.position(d)
        s = self.s
        self.o.realizeDynamics(s)
        force = np.array([a.getTendonForce(s) for a in self.muscles])
        speed = np.array([a.getLengtheningSpeed(s) for a in self.muscles])
        length = np.array([a.getFiberLength(s) for a in self.muscles])
        vel = np.array([a.getFiberVelocity(s) for a in self.muscles])
        # Velocity probes recover the full length derivative at fixed position.
        trial = os.State(s)
        for c in self.cs:
            c.setSpeedValue(trial, 0.0)
        rows = []
        for c in self.cs:
            c.setSpeedValue(trial, 1.0)
            self.o.realizeVelocity(trial)
            rows.append([-a.getLengtheningSpeed(trial) for a in self.muscles])
            c.setSpeedValue(trial, 0.0)
        R = np.array(rows)
        if self.direct or self.step_count % 50 == 0:
            reference = np.array(
                [[a.computeMomentArm(s, c) for a in self.muscles] for c in self.cs]
            )
            np.testing.assert_allclose(R, reference, atol=1e-8, rtol=0)
            if self.direct:
                R = reference
        self.step_count += 1
        torque = R @ force
        error = max(abs(R.T @ d.qvel[self.idx] + speed))
        power = abs(torque @ d.qvel[self.idx] + force @ speed)
        if (
            not np.isfinite([*force, *length, *vel, error, power]).all()
            or min(force) < 0
            or error > 1e-6
            or power > 1e-5
        ):
            raise ValueError(("transmission", error, power))
        for a, x in zip(self.muscles, length + h * vel, strict=True):
            if x <= 0:
                raise ValueError("fiber length")
            a.setFiberLength(s, float(x))
        return torque, force, error, power


def run(
    r,
    spine,
    root,
    f,
    ms,
    duration,
    *,
    integrator=None,
    drive=None,
    pause=False,
    clock=None,
):
    r.read(f)
    with np.load(root / f"dev01_{FRAMES.index(f) + 1}.npz") as raw:
        if raw["allow_training"] or raw["frames"].tolist() != [f]:
            raise ValueError("identity")
        q = raw["qpos"][0]
        act = raw["act"]
        expected = raw["forces"]
    m, d = r.m, r.d
    h = m.opt.timestep = ms / 1000
    if len(act) != 428 or np.any(act < r.start) or np.any(act > r.end):
        raise ValueError("act")
    for _, bank in r.extra.banks:
        bank.state = os.State(bank.clean_state)
    r.forward(q)
    F = r.force(act, lambda u: spine.start(d, u))
    np.testing.assert_allclose(F, expected, rtol=0, atol=1e-6)
    a = np.zeros(416)
    a[r.keep] = act[:358]
    fibers = r.b.equilibrate(r.L, a)[0]
    ticks = round(duration / ms)
    if ticks < 1 or abs(ms * ticks - duration) > 1e-9:
        raise ValueError("duration")
    if drive is not None:
        drive.bind(r, spine, act)
        if pause:
            yield None
    for k in range(ticks):
        if drive is not None:
            act = drive.current
            a[r.keep] = act[:358]
        err = tangent(r.ex, d)
        mj.mj_step1(m, d)
        if clock is not None:
            clock.before(r.ex, d, k * ms)
        r.b.routes.apply(m, d)
        fibers, host, _ = r.b.case.step(d.actuator_length[r.b.ids], fibers, a, h)
        d.qfrc_applied[:] = arms(m, d, np.eye(m.nv))[r.ids].T @ host[r.keep]
        d.qfrc_applied[:] += r.extra.step(m, d, h)
        H = r.thumb.matrix(m, d)
        thumbs = r.thumb.forces(d.ten_length[r.thumb.ids], -H @ d.qvel, act[420:])
        d.qfrc_applied[:] += H.T @ thumbs
        tau, force, speed_error, power_error = spine.step(d, h)
        d.qfrc_applied[spine.idx] += tau
        if getattr(r, "observe_host", None) is not None:
            r.observe_host(host[r.keep].copy())
        if k == 0:
            np.testing.assert_allclose(force, expected[380:420], rtol=0, atol=1e-6)
        if drive is not None:
            drive.advance(h)
        if integrator is None:
            mj.mj_step2(m, d)
        else:
            integrator.step(m, d)
        if np.any(d.warning.number) or not np.isfinite(d.qpos).all():
            raise ValueError("simulation")
        if clock is not None:
            clock.after(m, d, k * ms)
        loads = foot_loads(m, d)
        bad = list(violations(m, d.qpos))
        yield {
            "frame": f,
            "ms": ms,
            "tick": k + 1,
            "root_mm": 1000 * (d.qpos[2] - q[2]),
            "support_N": loads.sum(),
            "min_rear_N": loads[:, 0].min(),
            "peak_spine_N": max(force),
            "curve_mm": 1000 * err[1],
            "curve_deg": np.degrees(err[0]),
            "power_error_W": power_error,
            "speed_error_mps": speed_error,
            "outside": len(bad),
            "axes": " ".join(t[0] for t in bad),
            "max_violation": max([0.0] + [max(a - x, x - b) for _, x, a, b in bad]),
        }


if __name__ == "__main__":
    folder, lib, source, root, dest = map(Path, sys.argv[1:6])
    duration = int(sys.argv[6])
    count = int(sys.argv[7])
    r = Rig(folder, lib, source, thumb=True)
    for _, bank in r.extra.banks:
        bank.clean_state = os.State(bank.state)
    s = None
    orig = r.m.eq_data.copy()
    for arg in [x for x in sys.argv[8:] if x != "--direct"]:
        rows = []
        for f in FRAMES[:count]:
            r.m.eq_data[:] = orig
            r.read(f)
            if s is None:
                s = Spine(r, "--direct" in sys.argv[8:])
            rows.extend(run(r, s, root, f, float(arg), duration))
            print(rows[-1], flush=True)
            save(dest, "dynamic_" + arg, rows)
