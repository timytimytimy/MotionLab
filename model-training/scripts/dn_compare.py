"""Paired geometry, no force fitting. Evaluate each spine chart against its own source poses."""

import json
import sys
from pathlib import Path

import numpy as np
import opensim as os
from dn_case import Case
from mechanics import TRUNK, project, setup
from paired_mechanics import FILES, alias, axes, digest, key
from path_inventory import topology
from side_check import correct
from trunk_frames import variant

RL = ("rl9.osim", "8f30d0b64750b87eb7f705907862590535212b4afd7e919faa3fd7d1683d22ec")


def source(folder, g):
    f, h = RL if g == "leg" else FILES[g]
    if digest(folder / f) != h:
        raise ValueError(f)
    os.Logger.setLevelString("error")
    model = os.Model(str(folder / f))
    state = model.initSystem()
    muscles = {key(a.getName()): a for a in model.getMuscles()}

    def lengths(pose, names):
        for k, v in pose.items():
            c = model.getCoordinateSet().get(k)
            if not c.getRangeMin() <= v <= c.getRangeMax():
                raise ValueError((k, v))
            c.setValue(state, float(v), False)
        model.assemble(state)
        model.realizePosition(state)
        if any(
            abs(model.getCoordinateSet().get(k).getValue(state) - v) > 1e-6
            for k, v in pose.items()
        ):
            raise ValueError("assembly")
        return np.array([muscles[alias(n)].getLength(state) for n in names])

    return muscles, lengths


def polyline(m):
    # Pure removal ablation on the host. No sidesite or circle included.
    paths = [[m.site(x[0]).id for x in topology(m, i)[0]] for i in range(m.nu)]
    ends = np.cumsum([len(x) - 1 for x in paths])
    starts = np.r_[0, ends[:-1]]
    a, b = np.array([(u, v) for x in paths for u, v in zip(x, x[1:])]).T

    def calc(d):
        return np.add.reduceat(
            np.linalg.norm(d.site_xpos[a] - d.site_xpos[b], axis=1), starts
        )

    return calc


def transplant(c, m, names):
    pts = []
    joint = []
    coef = []
    starts = []
    for name in names:
        starts.append(len(pts))
        for p in c.model["muscles"][c.names.index(name)]["path"]:
            pts.append(m.body(c.model["bodies"][p["body"]]["name"]).id)
            if "coef" in p:
                joint.append(
                    m.joint(
                        {66: "knee_angle_r", 73: "knee_angle_l"}[p["cdof"]]
                    ).qposadr[0]
                )
                coef.append(p["coef"])
            else:
                joint.append(0)
                coef.append([p["off"]] + [[0, 0, 0]] * 4)
    coeff = np.asarray(coef)

    def calc(d):
        offsets = np.einsum("ij,ijk->ik", d.qpos[joint, None] ** np.arange(5), coeff)
        points = d.xpos[pts] + np.einsum(
            "ijk,ik->ij", d.xmat[pts].reshape(-1, 3, 3), offsets
        )
        lines = np.linalg.norm(np.diff(points, axis=0), axis=1)
        lines[np.array(starts[1:]) - 1] = 0
        return np.add.reduceat(lines, starts)

    return calc


def measure(c, m, folder, g):
    muscles, ref = source(folder, g)
    names = [n for n in c.names if alias(n) in muscles]
    if len(names) != {"arm": 100, "leg": 80, "torso": 164}[g]:
        raise ValueError("mapping")
    host = [m.actuator(n).id for n in names]
    ids = [c.names.index(n) for n in names]
    cord, pairs = axes(g)
    if g == "torso":
        cord = TRUNK[:3]
    straight = polyline(m)
    via = transplant(c, m, names) if g == "leg" else straight
    for p in range(5):
        d, _ = setup(m, p)
        # Shared small lumbar input, all mapped source coordinates checked on each call.
        for j in TRUNK:
            d.joint(j).qpos[0] = 0
        if g == "torso":
            for n, v in zip(
                cord,
                [(0, 0, 0), (-0.04, 0, 0), (0.02, 0, 0), (0, 0.015, 0), (0, 0, -0.01)][
                    p
                ],
            ):
                d.joint(n).qpos[0] = v

        def sample():
            project(m, d)
            q = c.pose(m, d)
            values = {v: d.joint(k).qpos[0] for k, v in pairs.items()}
            ref1 = ref(values, names)
            if g == "torso":
                for k, v in pairs.items():
                    if k in c.scale:
                        if k == "Abs_r3":
                            values[v] = q[7] * (1 + c.scale[k])
                        else:
                            values[v] = (
                                q[7 + ["FE", "LB", "AR"].index(k.split("_")[-1])]
                                * c.scale[k]
                            )
                ref2 = ref(values, names)
            else:
                ref2 = ref1
            return np.array(
                [
                    d.actuator_length[host],
                    straight(d)[host],
                    c.eval(q)[0][ids],
                    ref1,
                    ref2,
                    via(d) if g == "leg" else straight(d)[host],
                ]
            )

        L = sample()
        grads = []
        for joint in cord:
            keys = [joint] if g != "arm" else [joint, joint[:-1] + "l"]

            def delta(v):
                old = [d.joint(k).qpos[0] for k in keys]
                for k, x in zip(keys, old):
                    d.joint(k).qpos[0] = x + v
                val = sample()
                for k, x in zip(keys, old):
                    d.joint(k).qpos[0] = x
                return val

            grads.append((delta(-1e-5) - delta(1e-5)) / 2e-5)
        R = np.stack(grads, axis=-1)
        for i, name in enumerate(names):
            # One tied arm axis per side. A unilateral muscle does not span the contralateral joints.
            yield dict(
                name=name,
                p=p,
                group=g,
                length=L[:, i].tolist(),
                error=[max(abs(R[k, i] - R[3 + (k == 2), i])) for k in [0, 1, 2, 5]],
                arms=R[:, i].tolist(),
            )


def run(c, folder):
    m = variant(folder)
    correct(m)
    from lumbar_chart import restore_chart

    restore_chart(m, folder)
    for g in ("leg", "arm", "torso"):
        yield from measure(c, m, folder, g)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    c = Case(folder, sys.argv[2])
    for r in run(c, folder):
        print(json.dumps(r, allow_nan=False), flush=True)
