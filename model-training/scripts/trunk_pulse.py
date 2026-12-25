"""Full stationary OpenSim torso, prescribed excitation through activation and tendon force."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from activation_probe import rows
from paired_mechanics import FILES


def configure(o, matched, folder, library):
    from dn_case import Case

    case = Case(folder, library)
    for row in matched:
        i = case.names.index(row["name"])
        a = o.updMuscles().get(row["source"])
        t = case.t
        a.setMaxIsometricForce(float(t["fmax"][i]))
        a.setOptimalFiberLength(float(t["lopt"][i]))
        a.setTendonSlackLength(float(t["lslack"][i]))
        a.setPennationAngleAtOptimalFiberLength(
            float(np.arcsin(t["pen_h"][i] / t["lopt"][i]))
        )
        a.setMaxContractionVelocity(float(t["vmax"][i]))
    return case


def trial(folder, library, transfer=False):
    matched = [r for r in rows(folder) if r["group"] == "torso"]
    o = os.Model(str(folder / FILES["torso"][0]))
    for j in o.getCoordinateSet():
        j.setDefaultLocked(True)
    ctrl = os.PrescribedController()
    muscles = list(o.getMuscles())
    if transfer:
        # Diagnostic copy in memory. Keep the donor path, curve family and integrator.
        configure(o, matched, folder, library)
    for a in muscles:
        ctrl.addActuator(a)
        ctrl.prescribeControlForActuator(
            a.getName(), os.Sine(0.5, 10 * np.pi, -np.pi / 2, 0.5)
        )
    o.addController(ctrl)
    s = o.initSystem()
    for a in muscles:
        a.setActivation(s, 0.01)
    o.equilibrateMuscles(s)
    manager = os.Manager(o)
    manager.setIntegratorAccuracy(1e-8)
    manager.initialize(s)
    lookup = {a.getName(): a for a in muscles}
    m = [lookup[x["source"]] for x in matched]
    times = np.arange(0, 301) * 0.001
    states = []
    for t in times:
        st = manager.integrate(float(t)) if t else s
        o.realizeDynamics(st)
        states.append([[a.getActivation(st), a.getTendonForce(st)] for a in m])
    a, F = np.array(states).transpose(2, 1, 0)
    from dn_case import Case
    from joint_source import model
    from mechanics import project

    c = Case(folder, library)
    ids = [c.names.index(r["name"]) for r in matched]
    host = model(folder)
    d = mj.MjData(host)
    project(host, d)
    lengths = np.array([act.getLength(st) for act in m])
    base = d.actuator_length[[host.actuator(n).id for n in c.names]].copy()
    fmax = np.array([act.getMaxIsometricForce() for act in m])
    optimal = np.array([act.getOptimalFiberLength() for act in m])
    slack = np.array([act.getTendonSlackLength() for act in m])
    errors = {}
    for mode in ["same_length", "host_length", "relative_length"]:
        L = base.copy()
        if mode == "same_length":
            L[ids] = lengths
        elif mode == "relative_length":
            L[ids] = c.t["lslack"][ids] + (lengths - slack) / optimal * c.t["lopt"][ids]
        fiber = c.t["lopt"].copy()
        activation = np.full(416, 0.01)
        for _ in range(500):
            fiber, _, _ = c.step(L, fiber, activation, 0.001)
        forces = []
        for column in a.T:
            activation[ids] = column
            fiber, force, _ = c.step(L, fiber, activation, 0.001)
            forces.append(force[ids])
        errors[mode] = np.max(abs(np.array(forces).T - F), axis=1)
        errors[mode + "_relative"] = np.max(
            abs(np.array(forces).T / c.t["fmax"][ids, None] - F / fmax[:, None]), axis=1
        )
    for i, r in enumerate(matched):
        row = dict(
            name=r["name"],
            family=r["family"],
            donor_m=lengths[i],
            src_opt=optimal[i],
            src_slack=slack[i],
            host_opt=c.t["lopt"][ids[i]],
            host_slack=c.t["lslack"][ids[i]],
            relative_length_fmax_fraction=errors["relative_length_relative"][i],
            host_m=base[ids[i]],
            donor_fmax=fmax[i],
            host_fmax=c.t["fmax"][ids[i]],
            same_length_error_N=errors["same_length"][i],
            host_length_error_N=errors["host_length"][i],
            same_length_fmax_fraction=errors["same_length_relative"][i],
            host_length_fmax_fraction=errors["host_length_relative"][i],
            ref_min=min(a[i]),
            ref_peak=max(a[i]),
            force_min=min(F[i]),
            force_max=max(F[i]),
        )
        for source in ("host", "src"):
            p = np.array([r[source + "_on"], r[source + "_off"], 0.0])
            for ms in (1, 0.25):
                h = 0.001 * ms
                v = 0.01
                values = [v]
                for k in range(round(300 / ms)):
                    x = 0.5 - 0.5 * np.cos(10 * np.pi * k * h)
                    v += h * mj.mju_muscleDynamics(x, v, p)
                    if (k + 1) % round(1 / ms) == 0:
                        values.append(v)
                row[f"{source}_{ms}ms"] = max(abs(a[i] - values))
        yield row


if __name__ == "__main__":
    data = list(trial(Path(sys.argv[1]), sys.argv[2], sys.argv[3:] == ["--transfer"]))
    w = csv.DictWriter(sys.stdout, fieldnames=data[0].keys(), lineterminator="\n")
    w.writeheader()
    for r in data:
        w.writerow(
            {k: format(v, ".9g") if isinstance(v, float) else v for k, v in r.items()}
        )
