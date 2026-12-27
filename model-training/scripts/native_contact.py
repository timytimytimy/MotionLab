"""Native MuJoCo reference. No per-step position projection, hidden actuators or hand-coded contact forces."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from body_rollout import Body, Exact, arms, install
from physics_probe import clearance


def slider(ms, mu, speed, cone):
    # Translation-only 1 kg sphere realizes a single point with no rotational inertia coupling.
    m = mj.MjModel.from_xml_string(f"""<mujoco><option timestep="{ms / 1000}" cone="{cone}"/>
    <worldbody><geom type="plane" size="1 1 .1" friction="{mu}"/>
    <body pos="0 0 .02"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/>
    <geom type="sphere" size=".02" mass="1" friction="{mu}"/></body></worldbody></mujoco>""")
    d = mj.MjData(m)
    d.qvel[0] = speed
    for i in range(round(250 / ms)):
        mj.mj_step(m, d)
        yield [(i + 1) * ms, 1000 * d.qpos[1], 1000 * d.qpos[0], d.qvel[1], d.qvel[0]]


def wrist(spec):
    for side in "rl":
        for name, master in [
            ("wrist_hand_r1", "deviation"),
            ("wrist_hand_r3", "flexion"),
        ]:
            spec.add_equality(
                type=mj.mjtEq.mjEQ_JOINT,
                objtype=mj.mjtObj.mjOBJ_JOINT,
                name1=name + "_" + side,
                name2=master + "_" + side,
                active=True,
            )


def tangent(ex, d):
    # First-order local representation in the physical master coordinate. Residual is measured, not overwritten.
    m = ex.m
    err = [0.0, 0.0]
    for i, j in enumerate(m.eq_obj1id):
        n = m.joint(j).name
        if n not in ex.curves:
            continue
        parent, f = ex.curves[n]
        if parent != m.joint(m.eq_obj2id[i]).name:
            raise ValueError(n)
        x = float(d.joint(parent).qpos[0])
        u = os.Vector(1, x)
        slope = 1.0
        if parent in ex.curves:
            g = ex.curves[parent][1]
            for _ in range(5):
                u.set(0, u.get(0) - (g.calcValue(u) - x) / g.calcDerivative([0], u))
            if abs(g.calcValue(u) - x) > 1e-8:
                raise ValueError("wrist inverse")
            slope = g.calcDerivative([0], u)
        y = f.calcValue(u)
        a = f.calcDerivative([0], u) / slope
        b = (
            y
            - m.qpos0[m.jnt_qposadr[j]]
            - a * (x - m.qpos0[m.joint(parent).qposadr[0]])
        )
        m.eq_data[i, :5] = [b, a, 0, 0, 0]
        k = int(m.jnt_type[j] == mj.mjtJoint.mjJNT_SLIDE)
        err[k] = max(err[k], abs(d.joint(n).qpos[0] - y))
    return err


def native(*args, **kwargs):
    run = integrate(*args, **kwargs)
    try:
        next(run)
    except StopIteration as done:
        return done.value
    run.close()
    raise ValueError("use integrate for interactive runs")


def integrate(
    folder,
    lib,
    ms,
    cone,
    steps=100,
    extra=None,
    *,
    observer=None,
    before_step=None,
    muscle_observer=None,
    joint_start=False,
    initial_pose=None,
    preserve_chart=False,
    excitation=None,
    interactive=False,
    task_monitor=None,
):
    if task_monitor is not None and (
        not interactive
        or observer != task_monitor.after
        or before_step != task_monitor.before
    ):
        raise ValueError("unbound task monitor")
    # Private per-Session cache, never shared between workers. Restore both
    # MuJoCo (including the changing local chart) and OpenSim muscle states.
    from copy import copy

    cache = getattr(excitation, "reset_cache", None)
    if cache:
        b, ex, initial, state, act, eq, banks = cache["reset"]
        m = ex.m
        m.eq_data[:] = eq
        d = copy(initial)
        state, act = state.copy(), act.copy()
        z0, h = d.qpos[2], m.opt.timestep
        for (_, bank), values in zip(extra.banks, banks, strict=True):
            bank.state.setY(values)
            bank.model.realizeDynamics(bank.state)
    else:
        free = "chart" if preserve_chart else True
        b = Body(folder, lib, free)
        b.fiber_start = getattr(excitation, "fiber_start", "legacy")

        def hook(spec):
            wrist(spec)
            if extra is not None:
                extra.add(spec)

        ex = Exact(folder, free_shoulders=free, probe_hook=hook)
        m = ex.m
        install(ex)
        if getattr(excitation, "physical_frames", False):
            from squat_body import physical_frames

            physical_frames(m)
            physical_frames(b.m)
        if getattr(excitation, "lumbar_image", False):
            from lumbar_image import install_image

            if task_monitor is None or not preserve_chart:
                raise ValueError("source domain monitor required")
            install_image(m, folder)
        if (
            m.neq != (45 if preserve_chart else 35)
            or m.nu != 416
            or not np.all(m.eq_active0)
        ):
            raise ValueError(m.neq)
        d = mj.MjData(m)
        pose = b.initial if initial_pose is None else initial_pose(b, ex)
        # A one-time initializer can fit the floating base and joints together.
        d.qpos[:7] = b.root
        B = ex.forward(d, pose)
        floor = m.geom("floor").id
        initializer = getattr(getattr(extra, "audit", None), "load_start", None)
        if initializer is None:
            gaps = [c.dist for c in d.contact if floor in c.geom]
            airborne = not gaps and hasattr(ex, "web_ratio")
            if airborne:
                # A shorter leg can start above the contact margin. Query actual
                # colliders only, once at reset. Preserve the native standing IK.
                feet = {
                    m.body(n + "_" + side).id
                    for side in "rl"
                    for n in ("calcn", "toes")
                }
                gaps = [
                    mj.mj_geomDistance(m, d, floor, i, 1.0, None)
                    for i in range(m.ngeom)
                    if m.geom_bodyid[i] in feet
                    and (
                        (m.geom_contype[i] & m.geom_conaffinity[floor])
                        or (m.geom_conaffinity[i] & m.geom_contype[floor])
                    )
                ]
                if not gaps or not 0 < min(gaps) < 1:
                    raise ValueError("unresolved foot height")
            d.qpos[2] -= min(gaps)
            if airborne:
                B = ex.forward(d, pose)
                if not any(floor in c.geom for c in d.contact):
                    raise ValueError("missing foot contact at reset")
        else:
            m.opt.timestep = 0.001 * ms
            m.opt.cone = int(getattr(mj.mjtCone, "mjCONE_" + cone.upper()))
            m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_ACTUATION)
            initializer(m, d)
            b.root[:] = d.qpos[:7]
            B = ex.forward(d, pose)
        z0 = d.qpos[2]
        b.routes.apply(m, d)
        P = np.column_stack([np.eye(m.nv)[:, :6], B])
        L = d.actuator_length[b.ids].copy()
        if joint_start:
            act = extra.recruit_all(b, m, d, P, ex, L)
        else:
            act, _ = b.recruit(d, arms(m, d, P)[b.ids], L, P)
        if b.fiber_start == "final":
            b.fiber_start = "static"
        state, _ = b.equilibrate(L, act)
        h = m.opt.timestep = 0.001 * ms
        m.opt.cone = int(getattr(mj.mjtCone, "mjCONE_" + cone.upper()))
        m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_ACTUATION)
        if cache is not None:
            banks = [os.Vector(bank.state.getY()) for _, bank in extra.banks]
            cache.update(
                joint=extra,
                reset=(
                    b,
                    ex,
                    copy(d),
                    state.copy(),
                    act.copy(),
                    m.eq_data.copy(),
                    banks,
                ),
            )
    ids = np.array(
        [
            i
            for i in range(m.ngeom)
            if m.geom_contype[i]
            and m.body(m.geom_bodyid[i]).name.startswith(("calcn_", "toes_"))
        ]
    )
    trace = []
    axis = m.joint("sternoclavicular_r3_r")
    from body_variant import AC, SC

    shoulder = [k + "_" + s for s in "rl" for k in SC + AC]
    limit_ids = np.array([m.joint(n).id for n in shoulder])
    impulses = np.zeros(len(shoulder))
    impulse = 0.0
    poses = []
    ticks = round(steps / ms)
    if excitation is not None:
        if abs(ticks * ms - steps) > 1e-10:
            raise ValueError("nonintegral control window")
        if getattr(excitation, "joint", extra) is not extra:
            raise ValueError("drive bound to another shoulder bank")
        excitation.bind(m, b.ids, b.case.names, act, h, ticks)
    reduced = getattr(excitation, "reduced_knees", False)
    if reduced:
        from types import SimpleNamespace

        from trc_reduced import Knee

        if not interactive or not getattr(task_monitor, "full_domain", False):
            raise ValueError("unmonitored coordinate reduction")
        excitation.knee = Knee(SimpleNamespace(m=m, ex=ex), "knees")
    first = 0
    if interactive and getattr(excitation, "resume", None) is not None:
        from body_checkpoint import restore

        first, state, act = restore(excitation, ex, d, task_monitor)
    for k in range(first, ticks + 1):
        # The standing perturbation stop is not a squat depth threshold.
        stop = (
            abs(d.qpos[2] - z0) > 0.15
            if task_monitor is None
            else (False if first and k == first else task_monitor.invalid(m, d, k))
        )
        if interactive:
            if stop or k == ticks or k % excitation.repeat == 0:
                excitation.boundary = (k, d, state)
                command = yield (k, d, stop, k == ticks)
                if stop or k == ticks:
                    return
                excitation.accept(command)
            act = excitation.begin(k, act)
        err = tangent(ex, d)
        mj.mj_step1(m, d)
        b.routes.apply(m, d)
        fiber_step = getattr(excitation, "fiber_step", None) or b.case.step
        state, F, _ = fiber_step(d.actuator_length[b.ids], state, act, h)
        if muscle_observer is not None:
            muscle_observer(k * ms, b, d, act, state, F)
        d.qfrc_applied[:] = arms(m, d, np.eye(m.nv))[b.ids].T @ F
        if extra is not None:
            if k == 0 and not joint_start:
                extra.prepare(m, d, P, ex)
            d.qfrc_applied[:] += extra.step(m, d, h)
        if k * ms % 1 == 0:
            poses.append(d.qpos.copy().tolist())
        trace.append(
            [
                k * ms,
                1000 * (d.qpos[2] - z0),
                1000 * min(clearance(m, d, ids)),
                np.degrees(err[0]),
                1000 * err[1],
                max(abs(d.qvel)),
                max(abs(F)),
                np.degrees(d.joint(axis.name).qpos[0]),
                impulse,
            ]
        )
        if k == round(steps / ms) or stop:
            break
        if before_step is not None:
            before_step(ex, d, k * ms)
        if reduced:
            excitation.knee.step(m, d)
        else:
            mj.mj_step2(m, d)
        if excitation is not None:
            act = excitation.advance(k, act)
        if observer is not None:
            observer(m, d, k * ms)
        impulse += h * abs(d.qfrc_constraint[axis.dofadr[0]])
        sel = d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT
        impulses += (
            h
            * np.bincount(
                d.efc_id[sel], weights=abs(d.efc_force[sel]), minlength=m.njnt
            )[limit_ids]
        )
        if np.any(d.warning.number) or not np.isfinite(d.qpos).all():
            raise RuntimeError(d.time)
    return {
        "ms": ms,
        "cone": cone,
        "extra": extra is not None,
        "trace": trace,
        "qpos": poses,
        "limits": dict(zip(shoulder, impulses)),
        "levels": [] if extra is None else extra.codes,
    }


if __name__ == "__main__":
    for cone in ["pyramidal", "elliptic"]:
        for ms in [1, 0.5, 0.25]:
            print(
                json.dumps(
                    native(Path(sys.argv[1]), sys.argv[2], ms, cone), allow_nan=False
                ),
                flush=True,
            )
