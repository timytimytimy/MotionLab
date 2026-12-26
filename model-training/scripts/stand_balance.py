"""Decompose a native reduced-knee step without adding forces or clamping joints."""

import mujoco as mj
import numpy as np
from body_variant import AC, GH, SC


def geometry(m, name):
    import fcl

    g = m.geom(name)
    i = int(g.dataid[0])
    if g.type[0] != mj.mjtGeom.mjGEOM_MESH or i < 0:
        raise ValueError(name)
    a = m.mesh_vertadr[i]
    b = m.mesh_faceadr[i]
    v = m.mesh_vert[a : a + m.mesh_vertnum[i]].astype(float)
    f = m.mesh_face[b : b + m.mesh_facenum[i]]
    obj = fcl.BVHModel()
    obj.beginModel(len(f), len(v))
    obj.addSubModel(v, f)
    obj.endModel()
    return fcl.CollisionObject(obj)


THUMB = ("cmc_flexion", "cmc_abduction", "mp_flexion", "ip_flexion")
# Radians from stand_seed.py. Only used for synthetic free-hand standing resets.
GIRDLE_SEED = (
    -0.4156452814200736,
    0.29116556275055466,
    -0.012828170002160022,
    0.10367255756846316,
    0.2952461206094835,
)
THUMB_SEED = (
    -0.18012216940812706,
    0.054296382827329744,
    0.37766171640431817,
    0.26803174858180145,
)


def pose_delta(posture):
    if posture not in ("girdle", "girdle_thumb"):
        raise ValueError(posture)
    axes = dict(zip(SC + AC, GIRDLE_SEED, strict=True))
    if posture == "girdle_thumb":
        axes.update(zip(THUMB, THUMB_SEED, strict=True))
    return {k + "_" + s: v for k, v in axes.items() for s in "lr"}


class Gap:
    def __init__(self, m):
        self.objects = {
            key: geometry(m, key) for key in ("torso_geom_13", "scapula_l", "scapula_r")
        }
        self.m = m
        self.d = mj.MjData(m)
        self.minimum = np.full(2, np.inf)

    def __call__(self, q):
        import fcl

        d = self.d
        d.qpos[:] = q
        mj.mj_fwdPosition(self.m, d)
        for key, a in self.objects.items():
            a.setTransform(
                fcl.Transform(d.geom(key).xmat.reshape(3, 3), d.geom(key).xpos)
            )
        g = [
            1000
            * fcl.distance(
                self.objects["torso_geom_13"],
                self.objects["scapula_" + s],
                fcl.DistanceRequest(),
                fcl.DistanceResult(),
            )
            for s in "lr"
        ]
        self.minimum = np.minimum(self.minimum, g)
        return g


def group(m, side):
    elbow = m.joint("elbow_flex_" + side).dofadr[0]
    block = {
        "base": list(range(6)),
        "girdle": [],
        "arm": [],
        "distal": [],
        "others": [],
    }
    for i in range(6, m.nv):
        if i == elbow:
            continue
        ancestor = i
        while ancestor >= 0 and ancestor != elbow:
            ancestor = m.dof_parentid[ancestor]
        n = m.joint(m.dof_jntid[i]).name
        k = n[:-2]
        if not n.endswith("_" + side):
            part = "others"
        elif k in SC + AC or k.startswith("unrotscap"):
            part = "girdle"
        elif k in GH or k.startswith(("shoulder1", "unrothum")):
            part = "arm"
        elif ancestor == elbow:
            part = "distal"
        else:
            part = "others"
        block[part].append(i)
    return elbow, block


def reaction(m, d):
    types = d.efc_type
    q = {}
    for term, mask in [
        ("coupling", types == 0),
        ("friction", np.isin(types, [1, 2])),
        ("limit", np.isin(types, [3, 4])),
        ("contact", types >= 5),
    ]:
        force = np.empty(m.nv)
        mj.mj_mulJacTVec(m, d, force, d.efc_force * mask)
        q[term] = force
    np.testing.assert_allclose(sum(q.values()), d.qfrc_constraint, atol=1e-8, rtol=0)
    return q


def instrument(e):
    # Local to this episode. Do not alter the cached state, torque, M or solver.
    knee = e.session.live.knee
    original = knee.step
    trace = []
    m = e.m
    groups = [group(m, s) for s in "lr"]

    def measured(m, d):
        t = d.time
        if t >= 0.010 - 1e-10:
            return original(m, d)
        v = d.qvel.copy()
        M = np.empty((m.nv, m.nv))
        mj.mj_fullM(m, M, d.qM)
        jac = np.empty((3, m.nv))
        mj.mj_jacSubtreeCom(m, d, jac, 1)
        weight = (m.body_subtreemass[1] * m.opt.gravity) @ jac
        original(m, d)
        h = m.opt.timestep
        forces = {
            "muscle": d.qfrc_applied,
            "passive": d.qfrc_passive,
            "gravity": weight,
            "velocity": -d.qfrc_bias - weight,
            **reaction(m, d),
        }
        P = knee.P
        reduced_acc = (d.qvel[knee.keep] - v[knee.keep]) / h
        curve = d.qacc - P @ knee.last
        effective = P @ reduced_acc
        implicit = -h * m.dof_damping * effective
        rhs = sum(forces.values()) - M @ curve + implicit
        np.testing.assert_allclose(P.T @ (M @ effective - rhs), 0, atol=1e-6, rtol=0)
        for side, (j, blocks) in zip("lr", groups, strict=True):
            parts = {k: f[j] for k, f in forces.items()}
            parts.update(implicit=implicit[j], curvature=-(M @ curve)[j])
            for label, ix in blocks.items():
                parts["from_" + label] = -M[j, ix] @ effective[ix]
            net = sum(parts.values())
            if abs(net - M[j, j] * effective[j]) > 1e-6:
                raise ValueError("elbow balance")
            trace.append(
                {
                    "time_ms": t * 1000,
                    "side": side,
                    **parts,
                    "diag": M[j, j],
                    "net": net,
                    "continuous_acc": d.qacc[j],
                    "discrete_acc": effective[j],
                    "speed": d.qvel[j],
                }
            )

    knee.step = measured
    return trace


class Stretch:
    """Explicit control baseline. One window of length prediction, no joint targets."""

    def __init__(self, env):
        self.body = env.session.cache["reset"][0]
        self.extra = env.session.live.joint.ids
        drive = env.session.live.drive
        if drive.base_indices + drive.indices != list(range(438)):
            raise ValueError("muscle order")
        self.scale = np.r_[
            self.body.case.t["lopt"].ravel(),
            [a.getOptimalFiberLength() for a, _ in drive.parts],
        ]
        if self.scale.shape != (438,) or not np.all(self.scale > 0):
            raise ValueError("fiber lengths")
        self.m = env.m
        self.d = mj.MjData(self.m)
        self.dt = drive.period_s
        self.rest = self.lengths(env.fk.qpos, env.fk.qvel)[0]

    def lengths(self, q, v):
        d = self.d
        d.qpos[:] = q
        d.qvel[:] = v
        mj.mj_fwdPosition(self.m, d)
        mj.mj_fwdVelocity(self.m, d)
        self.body.routes.apply(self.m, d)
        return (
            np.r_[d.actuator_length[self.body.ids], d.ten_length[self.extra]],
            np.r_[d.actuator_velocity[self.body.ids], d.ten_velocity[self.extra]],
        )

    def predict(self, obs, deterministic=True):
        n = self.m.nq
        length, speed = self.lengths(obs[:n], obs[n : n + self.m.nv])
        a = (length - self.rest + self.dt * speed) / self.scale
        return np.clip(a, -1, 1).astype(np.float32), None
