"""Reproduce the segregated extensor bank's own tendon forces in OpenSim. No transplant."""

import sys
from pathlib import Path

import numpy as np
import opensim as os
from d0_chart import Source
from joint_source import checked
from native_report import save
from paired_mechanics import axes
from trc_family import family


def run(folder, root, capture=None):
    rig = Source(folder)
    os.Logger.setLevelString("error")
    model = os.Model(str(checked(folder, "torso")))
    initial = model.initSystem()
    muscles = [
        a
        for a in model.getMuscles()
        if family(a.getName()) in ("IL_R", "LTpT_R", "LTpT_T")
    ]
    if len(muscles) != 40:
        raise ValueError("extensor groups")
    coord = model.getCoordinateSet()
    c = coord.get("L1_T12_Flex_Ext")
    for i, f in enumerate([240, 654, 1080, 1496, 1911], 1):
        with np.load(root / f"dev01_{i}.npz") as raw:
            if raw["allow_training"] or raw["frames"].tolist() != [f]:
                raise ValueError("scope")
            rig.d.qpos[:] = raw["qpos"][0]
        qs = {
            v: rig.d.joint(k).qpos[0]
            for k, v in axes("torso")[1].items()
            if k != "Abs_r3"
        }
        if len(qs) != 18:
            raise ValueError("spine")
        for u in [0.0, 1.0]:
            state = os.State(initial)
            for name, q in qs.items():
                j = coord.get(name)
                if j.getLocked(state) or not j.getRangeMin() <= q <= j.getRangeMax():
                    raise ValueError(name)
                j.setValue(state, float(q), False)
            for a in muscles:
                a.setActivation(state, u)
            model.equilibrateMuscles(state)
            model.realizeDynamics(state)
            for name, q in qs.items():
                np.testing.assert_allclose(
                    coord.get(name).getValue(state), q, rtol=0, atol=1e-10
                )

            def vals(state=state):
                return np.array([a.getLength(state) for a in muscles])

            force = np.array([a.getTendonForce(state) for a in muscles])
            active = np.array([a.getActivation(state) for a in muscles])
            arm = np.array([a.computeMomentArm(state, c) for a in muscles])
            if capture is not None:
                capture(f, u, model, state, qs, muscles, force)
            h = 1e-6

            def offset(x, state=state, qs=qs, vals=vals):
                c.setValue(state, qs[c.getName()] + x, False)
                model.realizePosition(state)
                return vals()

            fd = (offset(-h) - offset(h)) / (2 * h)
            if not np.isfinite([arm, force, active, fd]).all() or min(force) < 0:
                raise ValueError("donor forces")
            yield {
                "frame": f,
                "request": u,
                "min_activation": min(active),
                "max_activation": max(active),
                "channels": len(muscles),
                "moment_Nm": arm @ force,
                "fd_moment_Nm": fd @ force,
                "max_arm_error_m": max(abs(fd - arm)),
                "positive": int(sum(arm > 0)),
            }


if __name__ == "__main__":
    folder, root, dest = map(Path, sys.argv[1:])
    save(dest, "donor", list(run(folder, root)))
