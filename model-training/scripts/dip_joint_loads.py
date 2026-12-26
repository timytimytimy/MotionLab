"""Read-only joint loads for an unforced, ground-supported CPU154 replay.

The solver leaves contact forces and qacc at the start of a substep, but
integrates qpos and qvel in place. All inverse dynamics here use a scratch
copy of the start state. No forward dynamics call is made on that copy.
"""

import mujoco as mj
import numpy as np

CUTS = ("lumbar5", "femur_r", "tibia_r", "talus_r", "femur_l", "tibia_l", "talus_l")


def memberships(m, body):
    inside = np.zeros((m.nbody, len(body)))
    for i in range(1, m.nbody):
        inside[i] = inside[m.body_parentid[i]]
        if i in body:
            inside[i, body.index(i)] = 1
    return inside


def segment_pull(inside, points, tension):
    """Sum tensile forces toward the other end of each crossing segment."""
    change = inside[:-1] - inside[1:]
    active = change.any(axis=1)
    vector = np.diff(points, axis=0)[active]
    lengths = np.linalg.norm(vector, axis=1)
    if np.any(lengths < 1e-10) or not np.isfinite(lengths).all():
        raise ValueError("invalid crossing segment")
    return change[active].T @ (vector / lengths[:, None]) * tension


class TendonCuts:
    """Use all 416 base and 22 shoulder transmissions, including moving paths."""

    def __init__(self, probe, inside):
        m = probe.b.m
        base = np.asarray(probe.muscle.ids)
        if np.any(m.actuator_trntype[base] != mj.mjtTrn.mjTRN_TENDON):
            raise ValueError("non-tendon transmission")
        self.inside = inside
        self.routes = probe.muscle.routes
        self.moving = {}
        self.paths = []
        extra = probe.b.session.live.joint.ids
        tendons = np.r_[m.actuator_trnid[base, 0], extra]
        self.gain = np.r_[m.actuator_gear[base, 0], np.ones(len(extra))]
        if len(tendons) != 438 or np.any(self.gain <= 0):
            raise ValueError("transmission layout")
        for j, tendon in enumerate(tendons):
            if j < len(base) and base[j] in self.routes.routes:
                actuator = base[j]
                items, _ = self.routes.routes[actuator]
                owners = [p[0] for p in items]
                if np.any(np.diff(inside[owners], axis=0)):
                    self.moving[j] = (actuator, owners)
                continue
            start = m.tendon_adr[tendon]
            sl = slice(start, start + m.tendon_num[tendon])
            kinds, obj = m.wrap_type[sl], m.wrap_objid[sl]
            sites = kinds == mj.mjtWrap.mjWRAP_SITE
            wrap = (kinds == mj.mjtWrap.mjWRAP_SPHERE) | (
                kinds == mj.mjtWrap.mjWRAP_CYLINDER
            )
            if not np.all(sites | wrap) or sites.sum() < 2:
                raise ValueError("unsupported path, pulley or fixed tendon")
            owners = m.site_bodyid[obj[sites]]
            possible = np.r_[owners, m.geom_bodyid[obj[wrap]]]
            if np.any(np.diff(inside[possible], axis=0)):
                self.paths.append((j, tendon, owners))

    def pull(self, m, d, force):
        force = force * self.gain
        result = np.zeros((self.inside.shape[1], 3))
        for j, (actuator, owners) in self.moving.items():
            _, _, xyz = self.routes.geometry(m, d, actuator)
            result += segment_pull(self.inside[owners], xyz, force[j])
        xyz = d.wrap_xpos.reshape(-1, 3)
        for j, tendon, sites in self.paths:
            start = d.ten_wrapadr[tendon]
            path = slice(start, start + d.ten_wrapnum[tendon])
            geom = d.wrap_obj.ravel()[path]
            site = geom == -1
            if site.sum() != len(sites) or np.any(geom < -1):
                raise ValueError("wrap ownership")
            owners = np.empty(len(geom), dtype=int)
            owners[site] = sites
            owners[~site] = m.geom_bodyid[geom[~site]]
            result += segment_pull(self.inside[owners], xyz[path], force[j])
        return result


def start_state(m, d, z):
    z.qpos[:] = d.qpos
    z.qvel[:] = d.qvel
    z.time = d.time
    z.xfrc_applied.fill(0)
    mj.mj_kinematics(m, z)
    mj.mj_comPos(m, z)
    mj.mj_comVel(m, z)


def ground(m, d, z):
    """Map the solved floor wrenches independently to generalized and body loads."""
    floor = m.geom("floor").id
    generalized = np.zeros(m.nv)
    feet = np.zeros((2, 3))
    for j, c in enumerate(d.contact):
        if c.efc_address < 0 or floor not in c.geom:
            continue
        first = c.geom1 == floor
        obj = c.geom2 if first else c.geom1
        body = m.geom_bodyid[obj]
        name = m.body(body).name
        if name not in ("calcn_r", "toes_r", "calcn_l", "toes_l"):
            raise ValueError("unexpected support")
        local = np.empty(6)
        mj.mj_contactForce(m, d, j, local)
        f, t = (1 if first else -1) * local.reshape(2, 3) @ c.frame.reshape(3, 3)
        feet["rl".index(name[-1])] += f
        mj.mj_applyFT(m, z, f, t, c.pos, body, generalized)
        z.xfrc_applied[body, :3] += f
        z.xfrc_applied[body, 3:] += t + np.cross(c.pos - z.xipos[body], f)
    return generalized, feet


def inverse(m, z, external):
    """Rigid-body demand with floor removed. No numerical armature in mj_rne."""
    if z.ncon or z.nefc:
        raise ValueError("scratch data must not contain solver contacts")
    tau = np.empty(m.nv)
    mj.mj_rne(m, z, 1, tau)
    net = tau - external
    # Only the measured floor wrenches were put in scratch xfrc_applied.
    mj.mj_rnePostConstraint(m, z)
    second = np.einsum("ij,ij->i", z.cdof, z.cfrc_int[m.dof_bodyid])
    np.testing.assert_allclose(second, net, atol=1e-7, rtol=0)
    return net


class JointLoads:
    def __init__(self, probe):
        m = probe.b.m
        if np.any(m.tendon_armature):
            raise ValueError("tendon armature requires its own bias term")
        self.z = mj.MjData(m)
        self.body = [m.body(n).id for n in CUTS]
        self.cuts = TendonCuts(probe, memberships(m, self.body))
        self.window = []
        self.rows = []
        self.pull = None

    def before(self, m, d, tension):
        if self.pull is not None or np.any(d.xfrc_applied):
            raise ValueError("unexpected external load or incomplete substep")
        start_state(m, d, self.z)
        # Use wrap geometry before mj_inverse recomputes transmission data.
        self.pull = self.cuts.pull(m, d, tension)

    def after(self, m, d, P, muscle, projection):
        z = self.z
        if self.pull is None or abs(d.time - z.time - m.opt.timestep) > 1e-10:
            raise ValueError("clock mismatch")
        z.qacc[:] = d.qacc
        external, feet = ground(m, d, z)
        net = inverse(m, z, external)
        passive = d.qfrc_passive
        internal = d.qfrc_constraint - external
        extra = d.qfrc_applied - muscle
        armature = m.dof_armature * z.qacc
        residual = P.T @ (net - muscle - passive - internal - extra + armature)
        err = np.max(np.abs(residual))
        if not np.isfinite(err) or err > 1e-6:
            raise ValueError(("reduced inverse balance", err))
        segment = z.cfrc_int[self.body, 3:].copy()
        self.window.append(
            dict(
                net_Nm=projection.T @ net,
                passive_Nm=projection.T @ passive,
                internal_constraint_Nm=projection.T @ internal,
                surface_Nm=projection.T @ extra,
                armature_Nm=projection.T @ armature,
                ground_N=feet,
                segment_N=segment,
                pull_N=self.pull,
                reaction_estimate_N=segment - self.pull,
                closure_peak=err,
            )
        )
        self.pull = None

    def finish(self, repeat):
        if len(self.window) != repeat or self.pull is not None:
            raise ValueError("incomplete inverse window")
        row = {}
        for name in self.window[0]:
            values = np.asarray([r[name] for r in self.window])
            if not np.isfinite(values).all():
                raise ValueError(name)
            row[name] = values.max() if name == "closure_peak" else values.mean(0)
        self.rows.append(row)
        self.window.clear()

    def export(self, support, moments):
        if len(self.rows) != len(support) or self.window or self.pull is not None:
            raise ValueError("incomplete inverse episode")
        x = {k: np.asarray([r[k] for r in self.rows]) for k in self.rows[0]}
        feet = x["ground_N"]
        np.testing.assert_allclose(
            feet[:, :, 2], support[:, 10:12] + support[:, 12:14], atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(
            feet.sum(1)[:, [0, 2]], support[:, 8:10], atol=1e-7, rtol=0
        )
        reconstructed = (
            moments.sum(1)
            + x["passive_Nm"]
            + x["internal_constraint_Nm"]
            + x["surface_Nm"]
            - x["armature_Nm"]
        )
        np.testing.assert_allclose(x["net_Nm"], reconstructed, atol=1e-6, rtol=0)
        return dict(x, cuts=CUTS, foot_order=("right", "left"))
