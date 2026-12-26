"""Can unmeasured wrist rotations separate the two hands? No marker overrides."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from native_report import save
from scipy.optimize import minimize
from trc_grasp import hand
from trc_rig import FRAMES, Rig
from upper_common import limits


def shape(m, d, ids, n):
    rotation = d.geom_xmat[ids].reshape(-1, 3, 3)
    local = n @ rotation
    size = m.geom_size[ids]
    capsule = size[:, 0] + size[:, 1] * abs(local[:, 2])
    ellipsoid = np.linalg.norm(local * size, axis=1)
    support = np.where(
        m.geom_type[ids] == mj.mjtGeom.mjGEOM_CAPSULE, capsule, ellipsoid
    )
    return d.geom_xpos[ids] @ n + support + m.geom_margin[ids]


def split(r, q, bounds):
    m, d = r.m, r.d
    r.forward(q)
    ids = [[i for i in np.flatnonzero(m.geom_contype) if hand(m, i) == s] for s in "rl"]
    if not all(m.geom_type[i] in (3, 4) for part in ids for i in part):
        raise ValueError("geometry")
    names = [j + "_" + s for j in ["flexion", "deviation"] for s in "rl"]
    pose = {n: q[k] for n, k in r.idx.items()}
    if any(abs(pose[n]) > 1e-9 for n in names):
        raise ValueError("wrist start")

    def evaluate(x):
        pose.update(zip(names, x[:4], strict=True))
        r.ex.forward(d, pose)
        n = x[4:7]
        return (
            np.r_[x[7] - shape(m, d, ids[0], n), -x[7] - shape(m, d, ids[1], -n)] * 1000
        )

    def objective(x):
        return x[:4] @ x[:4]

    choices = []
    for n in [
        np.array(v)
        for v in [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
    ]:
        seed = np.r_[np.zeros(4), n, np.mean(d.geom_xpos[ids[0] + ids[1]] @ n)]
        res = minimize(
            objective,
            seed,
            method="SLSQP",
            bounds=[*[bounds[k] for k in names]] + [(None, None)] * 4,
            constraints=[
                {"type": "eq", "fun": lambda x: x[4:7] @ x[4:7] - 1},
                {"type": "ineq", "fun": lambda x: evaluate(x) - 0.001},
            ],
            options={"maxiter": 75, "ftol": 1e-9},
        )
        margin = min(evaluate(res.x))
        if (
            res.success
            and margin >= 0.00099
            and abs(np.linalg.norm(res.x[4:7]) - 1) < 1e-6
        ):
            choices.append(res)
    if not choices:
        raise ValueError("infeasible")
    x = min(choices, key=lambda result: result.fun).x
    margin = min(evaluate(x))
    return d.qpos.copy(), x, margin


if __name__ == "__main__":
    folder, lib, source, path, dest = map(Path, sys.argv[1:])
    r = Rig(folder, lib, source, thumb=True)
    bounds = limits(folder)
    rows = []
    dest.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(FRAMES, 1):
        r.read(f)
        with np.load(path / f"dev01_{i}.npz") as raw:
            if raw["allow_training"] or raw["frames"].tolist() != [f]:
                raise ValueError("identity")
            q = raw["qpos"][0]
        y, x, gap = split(r, q, bounds)
        print(f, x, gap, flush=True)
        r.forward(y)
        _, res = r.full(y)
        print("residual", res, flush=True)
        if res > 1e-8:
            raise ValueError("infeasible")
        rows.append(
            {
                "frame": f,
                "max_wrist_deg": np.rad2deg(max(abs(x[:4]))),
                "projected_half_gap_mm": gap,
                "residual": res,
            }
        )
        save(dest, "clearance", rows)
        np.savez_compressed(
            dest / f"dev01_{i}.npz", frames=[f], qpos=y[None], allow_training=False
        )
