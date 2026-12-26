"""Experimental unilateral interface. FCL finds witnesses, MuJoCo supplies reaction."""

import fcl
import mujoco as mj
import numpy as np
from squat_env import SquatEnv

RIB = "torso_geom_13"
# CPU70 linked-host minimum over eight elevation poses, metres, before this study.
# A geometric sensitivity case, not anatomical tissue thickness or measured stiffness.
CLEARANCE = {"l": 0.00507006505, "r": 0.00502982892}


class Interface:
    def __init__(self, gap):
        self.gap = gap
        self.rows = []
        self.max_error = 0.0

    def add(self, m, d):
        # The strict guard already transformed the BVHs at the current boundary.
        if self.gap.m is not m or not np.array_equal(d.qpos, self.gap.d.qpos):
            raise ValueError("stale surface")
        active = []
        for side, margin in CLEARANCE.items():
            blade = "scapula_" + side
            result = fcl.DistanceResult()
            dist = fcl.distance(
                self.gap.objects[RIB],
                self.gap.objects[blade],
                fcl.DistanceRequest(enable_nearest_points=True),
                result,
            )
            if not np.isfinite(dist) or dist <= 0:
                raise ValueError("invalid surface")
            if dist >= margin:
                continue
            p, q = result.nearest_points
            if (
                not np.isfinite([p, q]).all()
                or abs(np.linalg.norm(q - p) - dist) > 1e-10
            ):
                raise ValueError("nearest points")
            v = (q - p) / dist
            t = np.cross(v, np.eye(3)[np.argmin(abs(v))])
            con = mj.MjContact()
            con.dim = 1
            con.dist = dist
            con.includemargin = margin
            con.geom1 = m.geom(RIB).id
            con.geom2 = m.geom(blade).id
            con.geom[:] = [con.geom1, con.geom2]
            con.flex[:] = con.elem[:] = con.vert[:] = -1
            con.pos[:] = (p + q) / 2
            con.frame[:3] = v
            con.frame[3:6] = t / np.linalg.norm(t)
            con.frame[6:] = np.cross(v, con.frame[3:6])
            for field in ("solref", "solimp"):
                value = getattr(m.geom(RIB), field)
                if not np.array_equal(value, getattr(m.geom(blade), field)):
                    raise ValueError(field)
                getattr(con, field)[:] = value
            con.efc_address = -1
            if mj.mj_addContact(m, d, con):
                raise RuntimeError("contact buffer")
            active.append(side)
        if active:
            mj.mj_makeConstraint(m, d)
            mj.mj_island(m, d)
            mj.mj_projectConstraint(m, d)
            mj.mj_referenceConstraint(m, d)
        return tuple(active)

    def measure(self, m, d, active):
        # Compare the native contact Jacobian with independent point Jacobians.
        for i, side in enumerate(active, d.ncon - len(active)):
            c = d.contact[i]
            j = c.efc_address
            if (
                j < 0
                or c.dim != 1
                or c.geom1 != m.geom(RIB).id
                or c.geom2 != m.geom("scapula_" + side).id
            ):
                raise ValueError("contact identity")
            f = np.zeros(6)
            mj.mj_contactForce(m, d, i, f)
            J, K = np.empty((2, 3, m.nv))
            v = c.frame[:3]
            mj.mj_jac(m, d, J, None, c.pos - v * c.dist / 2, m.geom_bodyid[c.geom1])
            mj.mj_jac(m, d, K, None, c.pos + v * c.dist / 2, m.geom_bodyid[c.geom2])
            normal = v @ (K - J)
            native = np.empty(m.nv)
            row = np.zeros(d.nefc)
            row[j] = 1
            mj.mj_mulJacTVec(m, d, native, row)
            speed = float(normal @ d.qvel)
            err = max(
                abs(speed - d.efc_vel[j]),
                max(abs(native - normal)),
                max(abs(native[:6])),
                max(abs(f[1:])),
            )
            if not np.isfinite([err, *f]).all() or err > 1e-8 or f[0] < 0:
                raise ValueError("invalid normal force")
            self.max_error = max(self.max_error, float(err))
            self.rows.append(
                (round(d.time * 1000, 6), side, c.dist * 1000, float(f[0]), speed)
            )


class RibTrial(SquatEnv):
    """Separate from the production task. No new action or external support."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.config = (*self.config, "cpu70-single-normal")

    def reset(self, **kwargs):
        out = super().reset(**kwargs)
        self.surface = Interface(self.session.clock.rib_gap)
        self.session.live.knee.surface = self.surface
        return out
