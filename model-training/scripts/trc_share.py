"""Resolve redundant spine orientation by minimum sum of squared physical hinge angles."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from d0_chart import Source
from lumbar_image import install_image
from native_report import save
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from trc_cross import error
from trc_domain import constrain
from trc_ranges import violations
from trc_thorax import markers, select


def solve(rig, q, goal):
    m, d = rig.m, rig.d
    d.qpos[:] = q
    keys = list(rig.factors) + ["T12_L1_FE", "T12_L1_LB", "T12_L1_AR"]
    nodes = keys + list(rig.dep)
    ids = [m.joint(n).qposadr[0] for n in nodes]
    B = np.zeros((len(nodes), 6))
    bounds = []
    for i, n in enumerate(keys):
        B[i, i] = rig.factors.get(n, 1)
        bounds.append(
            rig.bounds[:, 6 + rig.names.index(n)] if i < 3 else m.joint(n).range
        )
    for i, n in enumerate(nodes[6:], 6):
        parent, factor = rig.dep[n]
        B[i, keys.index(parent)] = factor
    a = m.joint("Abs_r3")
    (idx,) = np.flatnonzero(m.eq_obj1id == a.id)

    def residual(x):
        d.qpos[ids] = B @ x
        d.joint("Abs_r3").qpos[0] = (
            m.eq_data[idx, 1] * d.joint("flex_extension").qpos[0]
        )
        mj.mj_kinematics(m, d)
        return Rotation.from_matrix(
            d.body("torso").xmat.reshape(3, 3) @ goal.T
        ).as_rotvec()

    r = minimize(
        lambda x: np.sum((B @ x) ** 2),
        np.zeros(6),
        jac=lambda x: 2 * B.T @ (B @ x),
        bounds=bounds,
        method="SLSQP",
        constraints={"type": "eq", "fun": residual},
        options={"ftol": 1e-12, "maxiter": 200},
    )
    if (
        not r.success
        or np.linalg.norm(residual(r.x)) > 1e-8
        or list(violations(m, d.qpos))
    ):
        raise ValueError(r.message)
    return d.qpos.copy(), np.linalg.norm(q[ids]), np.linalg.norm(B @ r.x)


def run(folder, archive, src, out, mode):
    rig = Source(folder)
    install_image(rig.m, folder)
    constrain(rig)
    d = rig.d
    data = markers(archive)
    front = select(data, "front")
    back = data["C7"] - data["T10"]
    template = front[:50].mean(0) @ rig.basis
    out.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate([240, 654, 1080, 1496, 1911], 1):
        file = f"dev01_{i}.npz"
        with np.load(src / file) as pack:
            if pack["frames"].tolist() != [f] or pack["allow_training"]:
                raise ValueError("frame")
            q = pack["qpos"][0]
        d.qpos[:] = q
        mj.mj_kinematics(rig.m, d)
        pos = d.body("torso").xpos.copy()
        goal = d.body("torso").xmat.reshape(3, 3).copy()
        if mode == "front":
            goal = Rotation.align_vectors(front[f - 1], template)[0].as_matrix()
        elif mode != "same":
            raise ValueError("mode")
        y, a, b = solve(rig, q, goal)
        change = np.linalg.norm(d.body("torso").xpos - pos)
        held = error(goal @ rig.basis.T @ back[:50].mean(0), back[f - 1])
        np.savez_compressed(out / file, qpos=y[None], frames=[f], allow_training=False)
        yield dict(
            frame=f,
            before_rad=a,
            after_rad=b,
            torso_shift_mm=1000 * change,
            held_deg=held,
            **{
                n: d.joint(n).qpos[0]
                for n in [*rig.factors, "T12_L1_FE", "T12_L1_AR", "T12_L1_LB", "Abs_r3"]
            },
        )


if __name__ == "__main__":
    folder, archive, src, out, dest = map(Path, sys.argv[1:6])
    mode = sys.argv[6]
    save(dest, "share_" + mode, list(run(folder, archive, src, out, mode)))
