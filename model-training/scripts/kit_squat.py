"""Offline trajectory search for the stock 354-actuator model. No joint actuators."""

import argparse
from pathlib import Path

import numpy as np
from body_cpu import fixture, independent, mj, project
from mechanics import arms
from muscle_qp import allocate
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def model():
    m = fixture(False).compile()
    if (
        (m.nu, m.na, m.nq, m.nv) != (354, 354, 89, 88)
        or m.opt.timestep != 0.002
        or m.opt.integrator != 0
    ):
        raise ValueError("stock model")
    m.opt.iterations = 100
    m.opt.ls_iterations = 50
    return m


def tangent(m):
    ids = independent(m)
    return np.r_[np.arange(6), m.jnt_dofadr[ids]], np.r_[
        np.arange(7), m.jnt_qposadr[ids]
    ]


def basis(m, d):
    v, _ = tangent(m)
    B = np.eye(m.nv)[:, v]
    a, b = m.eq_obj1id, m.eq_obj2id
    x = (d.qpos - m.qpos0)[m.jnt_qposadr[b]]
    B[m.jnt_dofadr[a]] = np.where(
        (b >= 0)[:, None],
        (m.eq_data[:, 1:5] * np.arange(1, 5) * x[:, None] ** np.arange(4)).sum(1)[
            :, None
        ]
        * B[m.jnt_dofadr[b]],
        0,
    )
    return B


def gains(m, d):
    return np.array(
        [
            -mj.mju_muscleGain(
                L,
                V,
                m.actuator_lengthrange[i],
                m.actuator_acc0[i],
                m.actuator_gainprm[i, :9],
            )
            for i, (L, V) in enumerate(
                zip(d.actuator_length, d.actuator_velocity, strict=True)
            )
        ]
    )


def recruit(m, q, base=0.12):
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_forward(m, d)
    B = basis(m, d)
    R = arms(m, d, B).T * gains(m, d)
    need = B.T @ (d.qfrc_bias - d.qfrc_passive - d.qfrc_actuator)
    cols = []
    for s in "rl":
        for name in ["calcn", "toes"]:
            jac = np.empty((3, m.nv))
            bid = m.body(name + "_" + s).id
            for c in d.contact:
                if m.geom("floor").id not in c.geom or bid not in m.geom_bodyid[c.geom]:
                    continue
                mj.mj_jac(m, d, jac, None, c.pos, bid)
                f = min(c.friction[:2])
                rays = np.array([[f, -f, 0, 0], [0, 0, f, -f], [1.0, 1.0, 1.0, 1.0]])
                cols.extend((200 * B.T @ jac.T @ rays).T)
    if not cols:
        raise ValueError("no support")
    A = np.column_stack([R, *cols])
    x = allocate(A, need, np.r_[np.full(m.nu, base), np.zeros(len(cols))])
    return x[: m.nu], np.linalg.norm(A @ x - need)


def read_ref(path, m):
    with np.load(path, allow_pickle=False) as f:
        if float(f["frequency"]) != 100 or list(f["joint_names"]) != [
            m.joint(i).name for i in range(m.njnt)
        ]:
            raise ValueError("reference")
        q = f["qpos"]
    if (
        not np.isfinite(q).all()
        or q.shape != (len(q), m.nq)
        or np.max(abs(q[-1] - q[0])) > 1e-4
    ):
        raise ValueError("noncyclic")
    return q


def cycle(ref, rest):
    return np.concatenate((ref[:-1], np.repeat(ref[:1], rest, axis=0)))


def state(m, d):
    x = np.empty(mj.mj_stateSize(m, mj.mjtState.mjSTATE_FULLPHYSICS))
    mj.mj_getState(m, d, x, mj.mjtState.mjSTATE_FULLPHYSICS)
    return x


def retarget(m, folder, goal, pitch=15.0, width=0.31, compact=False):
    """Fit an offline IK seed to the Web export. Only the initial state is used at reset."""
    d = mj.MjData(m)
    orig = dict(np.load(folder / "web-40.npz", allow_pickle=False))
    read_ref(folder / "web-40.npz", m)
    source = goal if goal in (40, 60, 120) else 320
    web = dict(np.load(folder / f"web-{source}.npz", allow_pickle=False))
    read_ref(folder / f"web-{source}.npz", m)
    if not (0 < goal <= 320):
        raise ValueError("Web range")
    com_x = -0.045 if compact else -0.024
    ankle_weight = 2 if compact else 1
    q = orig["qpos"]
    d.qpos[:] = q[0]
    mj.mj_forward(m, d)
    ft = [m.body(n + "_" + s).id for s in "rl" for n in ("calcn", "toes")]
    tar = d.xpos[ft].copy()
    rot = d.xmat[ft].copy().reshape(-1, 3, 3)

    for i in range(2):
        sl = slice(i * 2, 2 * i + 2)
        sign = 2 * i - 1
        R = Rotation.from_euler("z", sign * (pitch - 30), degrees=True)
        tar[sl] = R.apply(tar[sl] - tar[2 * i]) + np.array(
            [-0.11, sign * width / 2, 0.0198]
        )
        rot[sl] = R.as_matrix() @ rot[sl]
    _v, qq = tangent(m)
    ids = independent(m)
    left, right = m.jnt_range[ids].T
    r0 = Rotation.from_quat(m.qpos0[[4, 5, 6, 3]])

    def obj(x, y, z):
        d.qpos[:3] = x[:3]
        d.qpos[3:7] = (Rotation.from_rotvec(x[3:6]) * r0).as_quat()[[3, 0, 1, 2]]
        d.qpos[qq[7:]] = x[6:]
        project(m, d)
        return np.r_[
            (d.xpos[ft] - tar).flatten() * 2500,
            (d.xmat[ft] - rot.reshape(-1, 9)).flatten() * 130,
            (d.subtree_com[1, :2] - [com_x, 0]) * 250,
            0 if z is None else (d.subtree_com[1, 2] - z) * 500,
            (x - y)
            * np.r_[
                np.ones(6), [10] * 3, [2] * 14, [1, 1, 1, 1, ankle_weight, 3, 3] * 2
            ],
        ]

    def prior(row):
        return np.r_[
            row[:3],
            (Rotation.from_quat(row[[4, 5, 6, 3]]) * r0.inv()).as_rotvec(),
            row[qq[7:]],
        ]

    def solve(y, z):
        seed = y.copy()
        seed[6:] = np.clip(seed[6:], left, right)
        r = least_squares(
            obj,
            seed,
            bounds=(np.r_[[-2] * 6, left], np.r_[[2] * 6, right]),
            args=(y, z),
            ftol=1e-8,
            max_nfev=35,
        )
        obj(r.x, y, z)
        return r.x

    y = prior(q[0])
    y[3:6] *= 0.35
    for i in [23, 30]:
        y[i : i + 7] = np.deg2rad([10, -5, -13, 12, 4, 0, 0])
    b = solve(y, None)
    start = d.subtree_com[1, 2]
    # Keep source's upper-body motion and use its changing flexion as an IK seed.
    xs = []
    grid = np.linspace(0, 1, 9)
    for k in grid:
        j = np.argmin(
            abs(web["checks"][: np.argmax(web["checks"][:, 0]) + 1, 0] - k * goal)
        )
        delta = prior(web["qpos"][j]) - prior(web["qpos"][0])
        for i in [23, 30]:
            delta[i + 1 : i + 3] *= 0.15
        if compact:
            delta[9:23] *= 0.07
            delta[6] -= k * 0.12
            for i in (23, 30):
                delta[i + 4] *= 0.79
        xs.append(solve(b + delta, start - k * goal / 1000))
    X = CubicSpline(grid, xs)(np.clip(web["checks"][:, 0] / source, 0, 1))
    poses = []
    cs = []
    for x in X:
        obj(x, x, None)
        poses.append(d.qpos.copy())
        cs.append(d.subtree_com[1].copy())

    if abs(np.ptp(cs, axis=0)[2] * 1000 - goal) > 1:
        raise ValueError("IK depth")
    return {
        "joint_names": orig["joint_names"],
        "qpos": poses,
        "jnt_type": orig["jnt_type"],
        "frequency": 100.0,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("web", type=Path)
    cli.add_argument("depth", type=int)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--compact", action="store_true", help="Alternative offline arm and COM prior"
    )
    args = cli.parse_args()
    np.savez(
        args.output, **retarget(model(), args.web, args.depth, compact=args.compact)
    )
