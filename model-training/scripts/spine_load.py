"""Preserve the host lumbar bend budget when subdividing its terminal segment."""

import json

import mujoco as mj
import numpy as np
from body_cpu import fixture
from body_variant import lat_reference, mobilize, release
from standing_cpu import controller, fit, torque_map, trial


def distribute(s):
    # Constant curvature over adjacent spans. Preserve the scalar polynomial
    # per anatomical axis. Finite rotations about different axes do not commute.
    a = np.linalg.norm(s.body("lumbar1").pos)
    b = np.linalg.norm(s.body("torso").pos + s.geom("torso_geom_1").pos)
    count = 0
    for e in list(s.equalities):
        if not e.name1.startswith("L1_L2_"):
            continue
        new = s.add_equality(
            type=e.type,
            name1=e.name1.replace("L1_L2", "T12_L1"),
            name2=e.name2,
            solref=e.solref,
            solimp=e.solimp,
            data=e.data.copy(),
        )
        new.data[:5] *= b / (a + b)
        e.data[:5] *= a / (a + b)
        count += 1
    if count != 3:
        raise ValueError("unexpected lumbar topology")


def build(shared, shoulders=False):
    s = fixture()
    mobilize(s)
    if shared:
        distribute(s)
    if shoulders:
        release(s)
    m = s.compile()
    lat_reference(m)
    return m


def balance(m, d):
    k = m.joint("T12_L1_FE").dofadr[0]
    saved = d.act.copy()
    d.act[:] = 0
    passive, gain = torque_map(m, d)
    J = np.zeros((m.nu, m.nv))
    mj.mju_sparse2dense(
        J, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind
    )
    moments = J[:, k] * d.actuator_force
    d.act[:] = saved
    mj.mj_forward(m, d)
    return dict(
        gravity_demand_Nm=d.qfrc_bias[k],
        passive_Nm=passive[k],
        max_active_extension_Nm=gain[k].clip(min=0).sum(),
        deficit_Nm=d.qfrc_bias[k] - passive[k] - gain[k].clip(min=0).sum(),
        passive_sources_Nm={
            m.actuator(i).name: moments[i] for i in np.argsort(-abs(moments))[:4]
        },
    )


def evaluate(m, ms, kg, record=None, *, thoracolumbar=False, online=False):
    m.opt.timestep = ms * 0.001
    d, r = fit(m)
    report = balance(m, d)
    for side in "rl":
        d.xfrc_applied[m.body("lunate_" + side).id, 2] = -kg * 9.81 / 2
    policy = controller(m, d, thoracolumbar=thoracolumbar, online=online)
    i = m.joint("T12_L1_FE").id
    samples = []

    def watch(state):
        row = [
            state.time,
            np.linalg.norm(state.qpos[:3] - d.qpos[:3]) * 1000,
            np.rad2deg(state.qpos[m.jnt_qposadr[i]]),
            state.qfrc_constraint[m.jnt_dofadr[i]],
        ]
        samples.append(row)
        if record and len(samples) % 2 == 1:
            record(m, state, row)
        return policy(state)

    result, _ = trial(m, d, watch)
    return dict(
        ms=ms,
        kg=kg,
        max_static_residual=float(max(abs(r))),
        initial=report,
        peak_constraint_Nm=max(abs(a[3]) for a in samples),
        trace=samples[::10],
        **result,
    )


if __name__ == "__main__":
    for shared, shoulders in [(False, False), (True, False), (True, True)]:
        m = build(shared, shoulders)
        for ms in (2, 1):
            for kg in (0, 5):
                row = evaluate(m, ms, kg)
                print(
                    json.dumps(
                        dict(shared=shared, shoulders=shoulders, **row), allow_nan=False
                    ),
                    flush=True,
                )
