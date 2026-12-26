"""Additional directly observed pelvic orientation from a centered marker cluster."""

import numpy as np
from d0_ground import mj
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


def cluster(path, *, thorax=False):
    from ground_c3d import c3d

    c = c3d(path)
    labels = [
        s.strip().removeprefix("QTMMod_")
        for s in c["parameters"]["POINT"]["LABELS"]["value"]
    ]
    raw = c["data"]["points"][:3].T / 1000
    js = [i for i, n in enumerate(labels) if n.startswith("pelvis_")]
    if thorax:
        js = [labels.index("trunk_" + n) for n in ("manu", "c7", "xyph", "t8")]
    if len(js) != (4 if thorax else 9) or np.any(
        c["data"]["meta_points"]["residuals"][0, js] < 0
    ):
        raise ValueError("cluster labels")
    P = raw[:, js]
    if not np.isfinite(P).all() or np.any(np.all(P == 0, axis=2)):
        raise ValueError("cluster dropout")
    # Same horizontal basis as d0_ground.qc
    toe = np.array(
        [
            raw[:, labels.index(s + "_foot_m2")]
            - raw[:, labels.index(s + "_foot_heel")]
            for s in "lr"
        ]
    ).mean((0, 1))
    toe[2] = 0
    toe /= np.linalg.norm(toe)
    Q = np.array([toe, np.cross([0, 0, 1], toe), [0, 0, 1]])
    return (P - P.mean(1, keepdims=True)) @ Q.T


def cross(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def left(v):
    t = np.linalg.norm(v)
    W = cross(v)
    if t < 1e-4:
        return np.eye(3) + W / 2 + W @ W / 6
    return np.eye(3) + (1 - np.cos(t)) / t**2 * W + (t - np.sin(t)) / t**3 * W @ W


def tangent(rig, x):
    """Source-to-MuJoCo velocity map at the current FK pose."""
    m, d = rig.m, rig.d
    B = np.zeros((m.nv, len(x)))
    B[:3, :3] = np.eye(3)
    U = left(x[3:6])
    B[3:6, 3:6] = d.xmat[1].reshape(3, 3).T @ U
    for i, n in enumerate(rig.names):
        B[m.joint(n).dofadr[0], 6 + i] = getattr(rig, "factors", {}).get(n, 1)
    for k, j in enumerate(m.eq_obj2id):
        if j < 0:
            continue
        u = d.qpos[m.jnt_qposadr[j]] - m.qpos0[m.jnt_qposadr[j]]
        B[m.jnt_dofadr[m.eq_obj1id[k]]] = B[m.jnt_dofadr[j]] * (
            m.eq_data[k, 1:5] @ [1, 2 * u, 3 * u * u, 4 * u**3]
        )
    if hasattr(rig, "refine_basis"):
        rig.refine_basis(x, B)
    return B


def evaluate(rig, x, target, neutral, obs):
    m, d = rig.m, rig.d
    fit = rig.fk(x)
    mj.mj_comPos(m, d)
    B = tangent(rig, x)
    Q = Rotation.from_rotvec(x[3:6]).as_matrix()
    U = left(x[3:6])
    pos = neutral @ Q.T
    error = np.r_[(fit - target).ravel(), (pos - obs).ravel()]
    J = []
    a, b = np.zeros((2, 3, m.nv))
    for j in np.ravel(rig.joints):
        mj.mj_jac(m, d, a, None, d.xanchor[j], m.jnt_bodyid[j])
        J.append(a @ B)
    if getattr(rig, "segment_only", False):
        # Both acromia participate in the centered trunk cluster only.
        if rig.torso_cluster is None:
            raise ValueError("missing trunk")
        center = (error[15:18] + error[33:36]) / 2
        jac_center = (J[5] + J[11]) / 2
        mask = np.ones(len(error), dtype=bool)
        mask[15:18] = False
        mask[33:36] = False
        error = error[mask]
        J = [v for i, v in enumerate(J) if i not in (5, 11)]
        if getattr(rig, "shoulder_midpoint", False):
            error = np.r_[error[:30], center, error[30:]]
            J.append(jac_center)
    for pt in pos:
        jac = np.zeros((3, len(x)))
        jac[:, 3:6] = -cross(pt) @ U
        J.append(jac)
    if hasattr(rig, "torso_cluster") and rig.torso_cluster is not None:
        template, observed = rig.torso_cluster
        btorso = m.body("torso").id
        pts = template @ d.xmat[btorso].reshape(3, 3).T
        error = np.r_[error, (pts - observed).ravel()]
        mj.mj_jacBody(m, d, None, b, btorso)
        for p in pts:
            J.append(-cross(p) @ b @ B)
    delta = d.xpos[rig.feet] - rig.goal_pos
    w = Rotation.from_matrix(
        d.xmat[rig.feet].reshape(2, 3, 3) @ rig.goal_R.transpose(0, 2, 1)
    ).as_rotvec()
    C = []
    D = []
    for i, j in enumerate(rig.feet):
        mj.mj_jacBody(m, d, a, b, j)
        C.append(a @ B)
        D.append(np.linalg.solve(left(w[i]), b @ B))
    return error, np.vstack(J), np.r_[delta.ravel(), w.ravel()], np.vstack(C + D)


def solve(rig, x, target, neutral, obs):
    prev = None
    cache = None

    def call(y):
        nonlocal prev, cache
        if prev is None or not np.array_equal(prev, y):
            prev = y.copy()
            cache = evaluate(rig, y, target, neutral, obs)
        return cache

    def obj(y):
        e, J, *_ = call(y)
        return e @ e, 2 * e @ J

    res = minimize(
        obj,
        x,
        method="SLSQP",
        jac=True,
        bounds=rig.bounds.T,
        constraints=[
            {"type": "eq", "fun": lambda y: call(y)[2], "jac": lambda y: call(y)[3]}
        ],
        options={"ftol": 1e-10, "maxiter": 150},
    )
    if not res.success or max(abs(call(res.x)[2])) > 1e-6:
        raise RuntimeError(res.message)
    return res.x
