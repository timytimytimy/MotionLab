"""Backward Euler for the CPU145 compressive layer. Unchanged geometry and potential."""

import fcl
import mujoco as mj
import numpy as np
from rib_elastic import K_N_M, Elastic
from rib_native import CLEARANCE, RIB
from squat_env import SquatEnv


class Backward(Elastic):
    def __init__(self, gap):
        super().__init__(gap)
        self.predicted = []

    def add(self, m, d):
        if not np.array_equal(d.qpos, self.gap.d.qpos) or self.gap.m is not m:
            raise ValueError("stale surface")
        self.gaps = np.empty(2)
        self.J = np.zeros((2, m.nv))
        for i, side in enumerate(CLEARANCE):
            name = "scapula_" + side
            res = fcl.DistanceResult()
            g = fcl.distance(
                self.gap.objects[RIB],
                self.gap.objects[name],
                fcl.DistanceRequest(enable_nearest_points=True),
                res,
            )
            if not np.isfinite(g) or g <= 0:
                raise ValueError("gap")
            self.gaps[i] = g
            p, q = res.nearest_points
            v = (q - p) / g
            mj.mj_applyFT(m, d, -v, np.zeros(3), p, m.geom(RIB).bodyid[0], self.J[i])
            mj.mj_applyFT(m, d, v, np.zeros(3), q, m.geom(name).bodyid[0], self.J[i])
            if abs(np.linalg.norm(v) - 1) > 1e-9 or max(abs(self.J[i, :6])) > 1e-10:
                raise ValueError("internal force")
        return ()

    def prepare_step(self, m, d, P, A):
        h = m.opt.timestep
        self.speed = self.J @ d.qvel
        self.G = self.J @ P
        self.y = np.array(list(CLEARANCE.values())) - self.gaps - h * self.speed
        D = P.T @ (m.dof_damping[:, None] * P)
        self.L = h * h * np.linalg.solve((A + h * D).T, self.G.T).T @ A

    def force(self, a):
        return K_N_M * np.maximum(self.y - self.L @ a, 0.0)

    def reduced(self, a):
        return self.G.T @ self.force(a)

    def apply(self, d, a):
        f = self.force(a)
        self.history.append((self.gaps, f))
        for i, s in enumerate(CLEARANCE):
            if f[i] > 0:
                self.rows.append(
                    (d.time * 1000, s, self.gaps[i] * 1000, f[i], self.speed[i])
                )
        d.qfrc_applied[:] += self.J.T @ f

    def check_step(self, m, v):
        g, f = self.history[-1]
        dx = m.opt.timestep * (self.J @ v)
        self.predicted.append(dx)
        expected = K_N_M * np.maximum(np.array(list(CLEARANCE.values())) - g - dx, 0.0)
        if not np.isfinite(f).all() or max(abs(f - expected)) > 1e-8:
            raise ValueError("implicit normal")

    def work(self, last_mm):
        stats = super().work(last_mm)
        g, f = map(np.array, zip(*self.history, strict=True))
        actual = np.vstack([g, np.array(last_mm) * 0.001])
        linear = np.array(self.predicted)

        def energy(x):
            return (
                0.5
                * K_N_M
                * np.maximum(np.array(list(CLEARANCE.values())) - x, 0.0) ** 2
            )

        w = (f * linear).sum(1)
        pred = (energy(g + linear) - energy(g)).sum(1)
        actual_storage = np.diff(energy(actual), axis=0).sum(1)
        if np.max(w + pred) > 1e-10:
            raise ValueError("nonpassive tangent")
        return stats | {
            "tangent_work_J": float(w.sum()),
            "tangent_error_J": float((w + pred).sum()),
            "geometry_error_J": float((actual_storage - pred).sum()),
            "peak_balance_J": float(max(w + actual_storage)),
            "actual_balance_J": float((w + actual_storage).sum()),
        }


class BackwardTrial(SquatEnv):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.config = (*self.config, "cpu70-backward")

    def reset(self, **kw):
        obs = super().reset(**kw)
        self.surface = Backward(self.session.clock.rib_gap)
        self.session.live.knee.surface = self.surface
        return obs


def secant(normal, delta, distance):
    """Minimum change to a gap differential to satisfy the finite chain rule."""
    den = delta @ delta
    if not den:
        if abs(distance) > 1e-12:
            raise ValueError("gap changed with no relative motion")
        return normal
    return normal + delta * ((distance - normal @ delta) / den)


class PredictedIntersection(ValueError):
    """A finite candidate reached the forbidden mesh boundary. Never integrate it."""

    def __init__(self, start, end):
        super().__init__("invalid predicted shoulder gap")
        self.start_mm = (np.asarray(start) * 1000).tolist()
        self.end_mm = (np.asarray(end) * 1000).tolist()


class Discrete(Backward):
    """Implicit compression with a discrete gap gradient on relative axes only."""

    def __init__(self, gap):
        from stand_balance import Gap

        super().__init__(gap)
        self.probe = Gap(gap.m)
        self.margin = np.array(list(CLEARANCE.values()))
        self.axes = []
        m = gap.m
        for side in CLEARANCE:
            body = m.geom("scapula_" + side).bodyid[0]
            ids = []
            while body != m.geom(RIB).bodyid[0]:
                if not body:
                    raise ValueError("rib must be upstream")
                start = m.body_dofadr[body]
                ids.extend(range(start, start + m.body_dofnum[body]))
                body = m.body_parentid[body]
            if not ids or np.any(
                m.jnt_type[m.dof_jntid[ids]] != mj.mjtJoint.mjJNT_HINGE
            ):
                raise ValueError("expected relative angular coordinates")
            self.axes.append(ids)
        self.refinements = 0
        self.peak = 0.0

    def prepare_step(self, m, d, P, A):
        h = m.opt.timestep
        if getattr(self, "hard_contact", False):
            self.advance = P
        else:
            D = P.T @ (m.dof_damping[:, None] * P)
            self.advance = P @ np.linalg.solve(A + h * D, A)
        self.start = self.J.copy()
        for i, ids in enumerate(self.axes):
            if np.max(abs(np.delete(self.J[i], ids)), initial=0) > 1e-10:
                raise ValueError("nonlocal gap derivative")
        self.linearize(m, d, P)

    def linearize(self, m, d, P):
        h = m.opt.timestep
        self.speed = self.J @ d.qvel
        self.G = self.J @ P
        self.y = self.margin - self.gaps - h * self.speed
        self.L = h * h * (self.J @ self.advance)

    def refine(self, m, d, P, a):
        h = m.opt.timestep
        delta = h * (d.qvel + h * (self.advance @ a))
        q = d.qpos.copy()
        mj.mj_integratePos(m, q, delta, 1.0)
        end = np.array(self.probe(q)) * 0.001
        if not np.isfinite(end).all():
            raise ValueError("nonfinite predicted shoulder gap")
        if min(end) <= 0:
            if not getattr(self, "hard_contact", False):
                raise PredictedIntersection(self.gaps, end)
            # A changing closest triangle can invalidate the tangent plane.
            # Estimate its secant on the separated side and repeat the solve.
            for i in np.flatnonzero(end <= 0):
                lo, hi = 0.0, 1.0
                for _ in range(24):
                    mid = (lo + hi) / 2
                    probe = d.qpos.copy()
                    mj.mj_integratePos(m, probe, delta, mid)
                    if self.probe(probe)[i] > 0:
                        lo = mid
                    else:
                        hi = mid
                if lo <= 0:
                    raise PredictedIntersection(self.gaps, end)
                ids = self.axes[i]
                self.J[i, ids] = secant(
                    self.start[i, ids], delta[ids] * lo, -self.gaps[i]
                )
            self.linearize(m, d, P)
            return True
        f = self.force(a)
        actual = end - self.gaps
        error = self.J @ delta - actual
        active = (end < self.margin) | (f > 0)
        if np.all(~active | (abs(error) < 1e-12)):
            return False
        for i, ids in enumerate(self.axes):
            if active[i]:
                self.J[i, ids] = secant(self.start[i, ids], delta[ids], actual[i])
        self.linearize(m, d, P)
        self.refinements += 1
        return True

    def audit(self, last_mm, count):
        # Check the generalized work actually delivered, separately on each side.
        g, f = map(np.asarray, zip(*self.history[-count:], strict=True))
        end = np.vstack((g[1:], np.asarray(last_mm) * 0.001))
        displacement = np.array(self.predicted[-count:])
        storage = (
            0.5
            * K_N_M
            * (
                np.maximum(0, self.margin - end) ** 2
                - np.maximum(0, self.margin - g) ** 2
            )
        )
        defect = f * displacement + storage
        if (
            not np.isfinite(defect).all()
            or np.max(defect) > 1e-9
            or np.max(abs(f - K_N_M * np.maximum(0, self.margin - end))) > 1e-6
        ):
            raise ValueError(("contact energy", np.max(defect)))
        self.peak = max(self.peak, float(np.max(defect)))
        return float(defect.sum())


class DiscreteTrial(SquatEnv):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.config = (*self.config, "rib-discrete-v1")
        self.hard_contact = False

    def enable_contact(self):
        """Select hard normals and hinge stops before opening a new episode."""
        self.enable_end_stops()
        if not self.hard_contact:
            self.config += ("mesh-normal-v2",)
            self.hard_contact = True

    def reset(self, **kw):
        obs = super().reset(**kw)
        self.boundary_obs = obs[0].copy()
        self.surface = Discrete(self.session.clock.rib_gap)
        knee = self.session.live.knee
        knee.surface = self.surface
        if self.hard_contact:
            from joint_stops import ContactStops

            self.surface.hard_contact = True
            knee.stops = ContactStops(self.m, knee.keep, self.surface)
        return obs

    def step(self, action):
        from trc_reduced import ContactConvergenceError

        begin = len(self.surface.history)
        try:
            result = super().step(action)
        except (PredictedIntersection, ContactConvergenceError) as exc:
            # The session has stopped before the proposed step. No end-of-window
            # state exists. Return only the previous boundary, marked unusable.
            self.close()
            clock = self.session.clock
            count = len(self.surface.history) - begin
            if count:
                self.surface.audit(clock.gaps, count)
            failure = {
                "reason": str(exc),
                "last_gap_mm": exc.start_mm
                if isinstance(exc, PredictedIntersection)
                else list(clock.gaps),
                "candidate_gap_mm": getattr(exc, "end_mm", None),
                "rejected_step": clock.steps + 1,
            }
            return (
                self.boundary_obs.copy(),
                0.0 if self.end_stops else -5.0,
                not self.end_stops,
                self.end_stops,
                {
                    "success": False,
                    "valid_transition": False,
                    "reason": str(exc),
                    "substep": clock.steps,
                    "observation_at_ms": 10 * self.elapsed,
                    "failure": failure,
                },
            )
        if result[-1]["valid_transition"]:
            self.boundary_obs = result[0].copy()
            count = len(self.surface.history) - begin
            result[-1]["contact_balance_J"] = self.surface.audit(
                self.session.clock.gaps, count
            )
        return result
