"""Paired rigid-tendon diagnostics with measured physical lengthening speed."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import opensim as os
from abdomen import SHA
from mechanics import (
    ARM,
    LEG,
    POSES,
    TRUNK,
    arms,
    build,
    gain,
    independent,
    project,
    setup,
)
from passive_audit import RAJ, digest

MOB = "f228704beb96410f590378f99e873b385e005d8efaaad5e532eb36bdf080f673"
FILES = {
    "arm": ("mob7.osim", MOB),
    "leg": ("raj.osim", RAJ),
    "torso": ("lumbar.osim", SHA),
}


def key(n):
    return re.sub(r"[.-]", "_", n)


def alias(n):
    n = n.removesuffix("_left")
    if n[:3] in ("FDP", "FDS", "EDC") and n[-1] in "2345":
        return n[:3] + "IMRL"[int(n[-1]) - 2]
    return key(n)


def axes(group):
    if group == "torso":
        pairs = dict(
            zip(
                TRUNK[:3],
                ["L5_S1_Flex_Ext", "L5_S1_Lat_Bending", "L5_S1_axial_rotation"],
            )
        )
        pairs["Abs_r3"] = "Abs_r3"
        for a, b in [
            ("L4_L5", "L4_L5"),
            ("L3_L4", "L3_L4"),
            ("L2_L3", "L2_L3"),
            ("L1_L2", "L1_L2"),
            ("T12_L1", "L1_T12"),
        ]:
            for i, j in zip(
                ["FE", "LB", "AR"], ["Flex_Ext", "Lat_Bending", "axial_rotation"]
            ):
                pairs[a + "_" + i] = b + "_" + j
        return TRUNK, pairs
    if group == "arm":
        q = [k + "_r" for k in ARM]
        return q, dict(
            zip(q, [k if k != "elbow_flex" else "elbow_flexion" for k in ARM])
        )
    q = [k + "_" + s for s in "rl" for k in LEG]
    return q, dict(zip(q, q))


def paired(m, folder, group, rigid=True):
    os.Logger.setLevelString("error")
    file, sha = FILES[group]
    path = folder / file
    if digest(path) != sha:
        raise ValueError(path)
    o = os.Model(str(path))
    if rigid:
        for a in o.getMuscles():
            if a.getConcreteClassName() == "Millard2012EquilibriumMuscle":
                a.set_ignore_tendon_compliance(True)
    state = o.initSystem()
    coords = list(o.getCoordinateSet())
    muscles = {key(a.getName()): a for a in o.getMuscles()}
    if len(muscles) != o.getMuscles().getSize():
        raise ValueError("ambiguous")
    matched = {
        m.actuator(i).name: muscles[alias(m.actuator(i).name)]
        for i in range(m.nu)
        if alias(m.actuator(i).name) in muscles
    }
    if len(matched) != {"torso": 164, "arm": 100, "leg": 80}[group]:
        raise ValueError(list(matched))
    donors = list(dict.fromkeys(alias(n) for n in matched))
    actuators = [muscles[k] for k in donors]
    names, pairs = axes(group)
    columns = [m.joint(i).name for i in independent(m)]
    for p in range(len(POSES)):
        d, B = setup(m, p)
        R = arms(m, d, B)

        def sample():
            project(m, d)
            for host, n in pairs.items():
                c = o.getCoordinateSet().get(n)
                value = d.joint(host).qpos[0]
                if not c.getRangeMin() <= value <= c.getRangeMax():
                    raise ValueError((n, value))
                c.setValue(state, value, False)
            o.assemble(state)
            o.realizePosition(state)
            err = max(
                abs(o.getCoordinateSet().get(n).getValue(state) - d.joint(h).qpos[0])
                for h, n in pairs.items()
            )
            if err > 1e-6:
                raise ValueError(("assembly", err))
            return np.array([a.getLength(state) for a in actuators]), np.array(
                [c.getValue(state) for c in coords]
            )

        def diff(h):
            moments = []
            tangents = []
            for n in names:
                x = d.joint(n).qpos[0]
                d.joint(n).qpos[0] = x - h
                low, u = sample()
                d.joint(n).qpos[0] = x + h
                high, v = sample()
                d.joint(n).qpos[0] = x
                moments.append((low - high) / (2 * h))
                tangents.append((v - u) / (2 * h))
            return np.array(moments).T, np.array(tangents)

        rough, _ = diff(1e-4)
        ref, tangent = diff(1e-5)
        lengths, _ = sample()

        def velocity(v):
            for c, speed in zip(coords, v):
                c.setSpeedValue(state, float(speed))
            o.realizeVelocity(state)

        velocity(np.zeros(len(coords)))
        for a in actuators:
            a.setActivation(state, 1.0)
        o.equilibrateMuscles(state)
        o.realizeDynamics(state)
        eq = [a.getActiveFiberForceAlongTendon(state) for a in actuators]
        for n, a in matched.items():
            i = m.actuator(n).id
            j = donors.index(alias(n))
            local = (
                [k[:-2] + "_l" for k in names]
                if group == "arm" and n.endswith("_left")
                else names
            )
            r = R[i, [columns.index(k) for k in local]]
            t = ref[j]
            lead = np.argmax(np.maximum(abs(r), abs(t)))
            length = d.actuator_length[i]
            host = [gain(m, i, length, v) for v in [-0.1, 0.0, 0.1]]
            velocity(np.zeros(len(coords)))

            def active():
                if rigid and a.getConcreteClassName() == "Millard2012EquilibriumMuscle":
                    o.realizeDynamics(state)
                    return a.getActiveFiberForceAlongTendon(state)
                return a.calcInextensibleTendonActiveFiberForce(state, 1.0)

            iso = active()
            other = [None, iso, None]
            k = np.argmax(abs(t))
            velocity(tangent[k])
            rate = a.getLengtheningSpeed(state)
            if abs(rate) > 1e-5 and abs(rate + t[k]) < 1e-5:
                for index, v in [(0, -0.1), (2, 0.1)]:
                    velocity(tangent[k] * (v / rate))
                    if abs(a.getLengtheningSpeed(state) - v) > 1e-6:
                        raise ValueError("speed")
                    other[index] = active()
            yield dict(
                method=a.getConcreteClassName(),
                name=n,
                donor=a.getName(),
                group=group,
                p=p,
                axis=local[lead],
                L=[length, lengths[j]],
                F=[host, other],
                eq=eq[j],
                scale=[m.actuator_gainprm[i, 2], a.getMaxIsometricForce()],
                R=[r[lead], t[lead]],
                Nm=[r[lead] * host[1], t[lead] * iso],
                arm_error=max(abs(r - t)),
                axis_error=local[np.argmax(abs(r - t))],
                fd=max(abs(t - rough[j])),
                speed_err=abs(rate + t[k]),
                torque_error=max(abs(r * host[1] - t * iso)),
            )


if __name__ == "__main__":
    for row in paired(
        build(False), Path(sys.argv[1]), sys.argv[2], rigid="native" not in sys.argv
    ):
        print(json.dumps(row, allow_nan=False), flush=True)
