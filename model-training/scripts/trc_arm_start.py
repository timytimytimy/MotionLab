"""One-time optical arm initializer, no shoulder equality during the simulation."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_variant import AC, GH, SC
from d0_chart import Source
from d0_ground import unit
from exact_joints import Exact
from native_report import save
from scipy.optimize import least_squares
from trc_cross import error
from trc_thorax import markers


def directions(data, side, start):
    S = side.upper()
    p, e = data[S + "SHO"][start], data[S + "ELB"][start]
    w = (data[S + "WRA"][start] + data[S + "WRB"][start]) / 2
    return unit(np.stack([e - p, w - e]))


def fit_arm(ex, d, linked, side, obs):
    m = ex.m
    keys = [key + "_" + side for key in [*GH, "elbow_flex"]]
    bounds = np.array([m.joint(n).range for n in keys]).T
    driver = keys[1]
    related = []
    for j in np.flatnonzero(linked.eq_obj2id == linked.joint(driver).id):
        name = linked.joint(linked.eq_obj1id[j]).name
        if name.startswith((*SC, *AC, "unrot")):
            related.append(
                (
                    name,
                    linked.eq_data[j, :5],
                    linked.qpos0[linked.joint(name).qposadr[0]],
                )
            )
    if len(related) != 10:
        raise ValueError(related)
    pose = {n: d.joint(n).qpos[0] for n in ex.names if n not in ex.curves}

    def estimate():
        a = d.joint(driver).xanchor
        e = d.joint(keys[-1]).xanchor
        w = d.joint("deviation_" + side).xanchor
        return unit(np.stack([e - a, w - e]))

    def residual(x):
        for v, n in zip(x, keys, strict=True):
            pose[n] = v
        u = x[1] - linked.qpos0[linked.joint(driver).qposadr[0]]
        for name, coefs, offset in related:
            if name in ex.names:
                pose[name] = offset + np.polynomial.polynomial.polyval(u, coefs)
        ex.forward(d, pose)
        return (estimate() - obs).ravel()

    initial = error(estimate(), obs)
    solutions = [
        least_squares(residual, start, bounds=bounds, max_nfev=100)
        for start in [bounds.mean(0), np.clip(np.zeros(4), *bounds)]
    ]
    x = min((r for r in solutions if r.success), key=lambda r: r.cost).x
    residual(x)
    margin = min(
        min(
            d.joint(n).qpos[0] - m.joint(n).range[0],
            m.joint(n).range[1] - d.joint(n).qpos[0],
        )
        for n, _, _ in related
    )
    if margin < -1e-8:
        raise ValueError("outside source arm range")
    final = error(estimate(), obs)
    return {
        "side": side,
        "initial_upper_deg": initial[0],
        "initial_forearm_deg": initial[1],
        "upper_deg": final[0],
        "forearm_deg": final[1],
        "elevation_deg": np.rad2deg(x[1]),
        "margin_rad": margin,
    }


def start(folder, archive, src, out):
    data = markers(archive)
    ex = Source(folder).ex
    m = ex.m
    d = mj.MjData(m)
    linked = Exact(folder).m
    out.mkdir(exist_ok=True, parents=True)
    for i, frame in enumerate([240, 654, 1080, 1496, 1911], 1):
        name = f"dev01_{i}.npz"
        with np.load(src / name, allow_pickle=False) as pack:
            (idx,) = np.flatnonzero(pack["frames"] == frame)
            d.qpos[:] = pack["qpos"][idx]
        mj.mj_kinematics(m, d)
        for side in "lr":
            yield dict(
                rep=i,
                frame=frame,
                **fit_arm(ex, d, linked, side, directions(data, side, frame - 1)),
            )
        np.savez_compressed(
            out / name, frames=[frame], qpos=d.qpos[None], allow_training=False
        )


if __name__ == "__main__":
    folder, archive, src, out, dest = map(Path, sys.argv[1:])
    save(dest, "arms", list(start(folder, archive, src, out)))
