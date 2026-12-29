"""Unmodified muscle laws, stock fingerless 354-channel body and offline Web IK."""

from pathlib import Path

import clarabel as cl
import mujoco as mj
import musclemimic_models as models
import numpy as np
import scipy.sparse as sp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def body_spec():
    spec = mj.MjSpec.from_file(str(models.get_xml_path("myofullbody")))
    spec.nkey = 0
    for k in list(spec.keys):
        spec.delete(k)
    for sensor in list(spec.sensors):
        if sensor.type != mj.mjtSensor.mjSENS_TOUCH:
            spec.delete(sensor)
    spec.body("Full Body").pos = [0, 0, 1]
    spec.body("Full Body").quat = [2**-0.5, 0, 0, 2**-0.5]
    spec.option.timestep = 0.002
    # Catalogue of distal finger coordinates excluded from the 354-channel body.
    skip = set(Path(__file__).with_name("omit.txt").read_text().splitlines())
    tendons = set()
    for a in list(spec.actuators):
        if "actuator " + a.name in skip:
            tendons.add(a.target)
            spec.delete(a)
    for t in list(spec.tendons):
        if t.name in tendons:
            spec.delete(t)
    for j in list(spec.joints):
        if "joint " + j.name in skip:
            spec.delete(j)
    return spec


def compile_body(spec):
    m = spec.compile()
    if (m.nu, m.na, m.nq, m.nv, m.nsensor) != (
        354,
        354,
        89,
        88,
        4,
    ) or m.opt.integrator != 0:
        raise ValueError("stock 354 body required")
    m.opt.iterations = 100
    m.opt.ls_iterations = 50
    return m


def model():
    return compile_body(body_spec())


def independent(m):
    if not (
        np.all(m.eq_type == mj.mjtEq.mjEQ_JOINT)
        and np.all(m.eq_active0)
        and not set(m.eq_obj1id).intersection(m.eq_obj2id)
    ):
        raise ValueError("expected one-level joint polynomials")
    return np.setdiff1d(np.arange(1, m.njnt), m.eq_obj1id)


def coupled_pose(m, d):
    """Complete dependent rows and read kinematics only, on an offline scratch state."""
    a, b = m.eq_obj1id, m.eq_obj2id
    u = np.where(b < 0, 0, (d.qpos - m.qpos0)[m.jnt_qposadr[b]])
    d.qpos[m.jnt_qposadr[a]] = m.qpos0[m.jnt_qposadr[a]] + (
        m.eq_data[:, :5] * u[:, None] ** np.arange(5)
    ).sum(1)
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)


def project(m, d):
    """Complete dependent coordinates and return dqvel / d(independent speed)."""
    ids = independent(m)
    basis = np.eye(m.nv)[:, m.jnt_dofadr[ids]]
    a, b = m.eq_obj1id, m.eq_obj2id
    u = np.where(b < 0, 0, (d.qpos - m.qpos0)[m.jnt_qposadr[b]])
    c = m.eq_data[:, :5]
    d.qpos[m.jnt_qposadr[a]] = m.qpos0[m.jnt_qposadr[a]] + (
        c * u[:, None] ** np.arange(5)
    ).sum(1)
    slope = (c[:, 1:] * np.arange(1, 5) * u[:, None] ** np.arange(4)).sum(1)
    basis[m.jnt_dofadr[a]] = np.where(
        b[:, None] < 0, 0, slope[:, None] * basis[m.jnt_dofadr[b]]
    )
    mj.mj_forward(m, d)
    return basis


def arms(m, d, B):
    J = np.zeros((m.nu, m.nv))
    mj.mju_sparse2dense(
        J, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind
    )
    return -J @ B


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


def allocate(A, b, base):
    n = len(base)
    k = len(b)
    identity = sp.eye(n, format="csc")
    Q = sp.diags(np.r_[np.full(n, 0.01), np.ones(k)], format="csc")
    G = sp.bmat([[A, -sp.eye(k)], [identity, None], [-identity, None]], format="csc")
    cfg = cl.DefaultSettings()
    cfg.verbose = False
    sol = cl.DefaultSolver(
        Q,
        np.r_[-0.01 * base, np.zeros(k)],
        G,
        np.r_[b, np.ones(n), np.zeros(n)],
        [cl.ZeroConeT(k), cl.NonnegativeConeT(2 * n)],
        cfg,
    ).solve()
    if str(sol.status) not in ("Solved", "AlmostSolved"):
        raise ValueError(sol.status)
    return np.clip(sol.x[:n], 0, 1)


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


def state(m, d):
    x = np.empty(mj.mj_stateSize(m, mj.mjtState.mjSTATE_FULLPHYSICS))
    mj.mj_getState(m, d, x, mj.mjtState.mjSTATE_FULLPHYSICS)
    return x


def retarget(
    m, folder, goal, pitch=15.0, width=0.31, *, standing_only=False, kinematic=True
):
    """Fit an offline IK seed to the Web export. Only the initial state is used at reset."""
    d = mj.MjData(m)
    orig = dict(np.load(folder / "web-40.npz", allow_pickle=False))
    read_ref(folder / "web-40.npz", m)
    source = goal if goal in (40, 60, 120) else 320
    web = dict(np.load(folder / f"web-{source}.npz", allow_pickle=False))
    read_ref(folder / f"web-{source}.npz", m)
    if not (0 < goal <= 320):
        raise ValueError("Web range")
    com_x = -0.024
    ankle_weight = 1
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
        if kinematic:
            coupled_pose(m, d)
        else:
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
        xs.append(solve(b + delta, start - k * goal / 1000))
        if standing_only and len(xs) == 3:
            # The original Web clip can start slightly below the first IK
            # node. PCHIP on its first interval only needs the first three nodes.
            tau = np.clip(web["checks"][0, 0] / source, 0, 1)
            if tau <= grid[1]:
                first = PchipInterpolator(grid[:3], xs)(tau)
                obj(first, first, None)
                return {"stand": d.qpos.copy()}
    interpolate = PchipInterpolator
    X = interpolate(grid, xs)(np.clip(web["checks"][:, 0] / source, 0, 1))
    poses = []
    cs = []
    for x in X:
        obj(x, x, None)
        poses.append(d.qpos.copy())
        cs.append(d.subtree_com[1].copy())

    if standing_only:
        return {"stand": poses[0]}
    if abs(np.ptp(cs, axis=0)[2] * 1000 - goal) > 1:
        raise ValueError("IK depth")
    return {
        "joint_names": orig["joint_names"],
        "qpos": poses,
        "jnt_type": orig["jnt_type"],
        "frequency": 100.0,
    }
