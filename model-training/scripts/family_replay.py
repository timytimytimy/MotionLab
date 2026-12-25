"""Paired OpenSim laws on identical length inputs. Neither Thelen control is a source file."""

import sys
from pathlib import Path

import numpy as np
import opensim as os
from native_report import save
from trunk_pulse import FILES, configure, rows


def build(folder, lib, moving, trace=None):
    matched = [
        r
        for r in rows(folder)
        if r["group"] == "torso" and r["family"] == "Millard2012EquilibriumMuscle"
    ]
    donor = os.Model(str(folder / FILES["torso"][0]))
    case = configure(donor, matched, folder, lib)
    state = donor.initSystem()
    swap = {x["muscle"]: x for x in case.model["_conversion"]["model_swap"]["muscles"]}
    rig = os.Model()
    ctrl = os.PrescribedController()
    groups = []
    ids = []
    lengths = []
    for j, row in enumerate(matched):
        n = row["name"]
        i = case.names.index(n)
        assert (
            swap[n]["source"] == "Lumbar_C_210"
            and swap[n]["source_class"] == "Thelen2003Muscle"
        )
        assert case.model["muscles"][i]["millard_set"] == "thelen2003"
        src = donor.getMuscles().get(row["source"])
        L = src.getLength(state)
        b = os.Body("b" + str(j), 1, os.Vec3(0), os.Inertia(1))
        joint = os.SliderJoint("j" + str(j), rig.getGround(), b)
        q = joint.updCoordinate()
        amp = 0.05 * src.getOptimalFiberLength() if moving else 0
        if trace is None:
            curve = os.Sine(amp, 4 * np.pi, -np.pi / 2, L + amp)
        else:
            curve = os.SimmSpline()
            for tick, x in enumerate(trace[:, 0, i]):
                curve.addPoint(tick * 0.001, float(x))
        q.setPrescribedFunction(curve)
        q.setDefaultIsPrescribed(True)
        rig.addBody(b)
        rig.addJoint(joint)
        group = []
        for kind, ref in [
            ("millard", src),
            ("thelen_default", None),
            ("thelen_RA", donor.getMuscles().get("rect_abd_r")),
        ]:
            raw = ref.clone() if ref is not None else os.Thelen2003Muscle()
            a = os.Muscle.safeDownCast(raw)
            a.setName(n + "_" + kind)
            a.setMaxIsometricForce(src.getMaxIsometricForce())
            a.setOptimalFiberLength(src.getOptimalFiberLength())
            a.setTendonSlackLength(src.getTendonSlackLength())
            a.setPennationAngleAtOptimalFiberLength(
                src.getPennationAngleAtOptimalFiberLength()
            )
            a.setMaxContractionVelocity(src.getMaxContractionVelocity())
            g = a.updGeometryPath()
            g.updWrapSet().clearAndDestroy()
            g.updPathPointSet().clearAndDestroy()
            a.addNewPathPoint("start", rig.getGround(), os.Vec3(0))
            a.addNewPathPoint("end", b, os.Vec3(0))
            obj = getattr(os, a.getConcreteClassName()).safeDownCast(a)
            obj.setActivationTimeConstant(0.01)
            obj.setDeactivationTimeConstant(0.04)
            rig.addForce(a)
            raw.thisown = False
            ctrl.addActuator(a)
            ctrl.prescribeControlForActuator(
                a.getName(),
                os.Sine(0.4, 4 * np.pi, -np.pi / 2, 0.5)
                if trace is None
                else os.Constant(max(0.01, float(trace[0, 1, i]))),
            )
            group.append((kind, a, raw))
        groups.append(group)
        ids.append(i)
        lengths.append(L)
    assert len(set(ids)) == 18
    rig.addController(ctrl)
    return rig, groups, case, ids, np.array(lengths), donor


def replay(folder, lib, moving):
    rig, groups, c, ids, base, donor = build(folder, lib, moving)
    s = rig.initSystem()
    for group in groups:
        for _, a, _ in group:
            a.setActivation(s, 0.1)
    rig.equilibrateMuscles(s)
    manager = os.Manager(rig)
    manager.setIntegratorAccuracy(1e-8)
    manager.initialize(s)
    lengths = c.t["lopt"] + c.t["lslack"]
    lengths[ids] = base
    fiber = c.t["lopt"].copy()
    for _ in range(1000):
        fiber, F, _ = c.step(lengths, fiber, 0.1, 0.001)
    prior = fiber.copy()
    fiber, F, _ = c.step(lengths, fiber, 0.1, 0.001)
    drift = max(abs(fiber[ids] - prior[ids]))
    histories = {1: fiber.copy(), 4: fiber.copy()}
    ref = []
    predicted = {1: [], 4: []}
    trace = []
    for k in range(2001):
        t = k * 0.00025
        st = manager.integrate(t) if k else s
        rig.realizeDynamics(st)
        wave = 0.5 - 0.5 * np.cos(4 * np.pi * t)
        u = groups[0][0][1].getActivation(st)
        lengths[ids] = base + (0.1 * wave * c.t["lopt"][ids] if moving else 0)
        for stride in histories:
            if k % stride:
                continue
            if k:
                histories[stride], force, _ = c.step(
                    lengths, histories[stride], u, 0.00025 * stride
                )
            else:
                force = F
            if k % 4 == 0:
                predicted[stride].append(force[ids])
        if k % 4:
            continue
        obs = np.array(
            [
                [
                    [a.getLength(st), a.getActivation(st), a.getTendonForce(st)]
                    for _, a, _ in g
                ]
                for g in groups
            ]
        )
        np.testing.assert_allclose(
            obs[:, :, 0], np.repeat(lengths[ids, None], 3, axis=1), rtol=0, atol=1e-8
        )
        np.testing.assert_allclose(obs[:, :, 1], u, rtol=0, atol=1e-7)
        ref.append(obs[:, :, 2])
        if k % 40 == 0:
            i = ids.index(c.names.index("EO4_r"))
            trace.append(
                dict(
                    moving=moving,
                    ms=k // 4,
                    length_m=lengths[ids[i]],
                    activation=u,
                    dn_N=predicted[1][-1][i],
                    **{
                        label: obs[i, j, 2] for j, (label, _, _) in enumerate(groups[i])
                    },
                )
            )
    output = []
    for stride, pred in predicted.items():
        err = (np.asarray(pred)[:, :, None] - np.array(ref)) / c.t["fmax"][ids][
            None, :, None
        ]
        for j, i in enumerate(ids):
            for h, (label, _, _) in enumerate(groups[j]):
                y = err[:, j, h]
                output.append(
                    dict(
                        name=c.names[i],
                        moving=moving,
                        step_ms=0.25 * stride,
                        reference=label,
                        rms=np.sqrt(np.mean(y * y)),
                        peak=max(abs(y)),
                        peak_ms=int(abs(y).argmax()),
                        initial=y[0],
                        drift_m=drift,
                    )
                )
    return output, trace


if __name__ == "__main__":
    data = [replay(Path(sys.argv[1]), sys.argv[2], m) for m in [False, True]]
    for key, rows_ in zip(["families", "eo4"], zip(*data)):
        save(Path(sys.argv[3]), key, rows_[0] + rows_[1])
