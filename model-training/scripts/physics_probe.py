"""Audit accepted steps without changing the state or the controller."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_rollout import Body
from body_variant import AC, SC


def clearance(m, d, ids):
    # Analytic support against a horizontal plane, independent of collision generation.
    if not len(ids):
        raise ValueError("empty foot")
    z = d.geom_xpos[ids, 2] - d.geom_xpos[m.geom("floor").id, 2]
    axis = d.geom_xmat[ids, 6:9]
    size = m.geom_size[ids]
    kind = m.geom_type[ids]
    if not np.isin(
        kind, [mj.mjtGeom.mjGEOM_CAPSULE, mj.mjtGeom.mjGEOM_ELLIPSOID]
    ).all():
        raise ValueError("unverified foot")
    return z - np.where(
        kind == mj.mjtGeom.mjGEOM_CAPSULE,
        size[:, 0] + size[:, 1] * abs(axis[:, 2]),
        np.linalg.norm(size * axis, axis=1),
    )


class Probe:
    def __init__(self, body):
        m = body.m
        self.ids = np.array(
            [
                i
                for i in range(m.ngeom)
                if m.geom_contype[i]
                and m.body(m.geom_bodyid[i]).name.startswith(("calcn_", "toes_"))
            ]
        )
        self.names = list(body.ex.names)
        self.axes = [self.names.index(n + "_" + s) for s in "rl" for n in SC + AC]
        self.fe = self.names.index("T12_L1_FE")
        self.work = np.zeros(5)
        self.duration = np.zeros(len(self.axes))
        self.peak = np.zeros(len(self.axes))
        self.total = np.zeros(len(self.axes))
        self.rows = []
        self.gap = 0.0
        self.missed = 0
        self.positive = 0.0
        self.error = 0.0
        self.worst = 0.0
        self.peak_sc = 0.0
        self.direct = []
        self.static = []

    def __call__(self, b, d, t, h, P, H, u, v, D, z, mus, push, damp, last):
        m = b.m
        gaps = clearance(m, d, self.ids)
        self.gap = min(self.gap, min(gaps))
        touching = set(
            d.contact.geom[(d.contact.geom == m.geom("floor").id).any(axis=1)].flatten()
        )
        self.missed += sum(int(i not in touching) for i in self.ids[gaps < -1e-8])
        E = 0.5 * u @ H @ u - m.body_mass @ d.xipos @ m.opt.gravity
        if t == 0:
            self.E0 = E
        diff = E - self.E0 - sum(self.work)
        self.error = max(self.error, abs(diff))
        n = len(b.q)
        lim = z[:n] - z[n : 2 * n]
        J = D[2 * n :].T @ z[2 * n :]
        if t % 10 == 0 or last:
            self.rows.append(
                [
                    t,
                    d.qpos[2],
                    np.degrees(b.q[self.fe]),
                    np.degrees(b.q[self.axes[4]]),
                    1000 * min(gaps),
                    E - self.E0,
                    *self.work,
                    diff,
                ]
            )
        if t == 0:
            from mechanics import arms

            R = arms(m, d, P)[b.ids]
            L = d.actuator_length[b.ids].copy()
            low, high = [b.equilibrate(L, x)[1] for x in (0.0, 1.0)]
            bias = P.T @ (d.qfrc_passive - d.qfrc_bias)
            for i in self.axes:
                lo, hi = R[:, i + 6] * low, R[:, i + 6] * high
                self.static.append(
                    [
                        self.names[i],
                        bias[i + 6],
                        sum(np.minimum(lo, hi)),
                        sum(np.maximum(lo, hi)),
                        mus[i + 6],
                    ]
                )
        if last:
            return
        a = np.abs(lim[self.axes])
        self.total += a
        self.peak = np.maximum(self.peak, a / h)
        self.duration += h * (a / h > 1e-4)
        torques = np.vstack(
            [
                mus,
                P.T @ d.qfrc_passive - damp @ (v - u),
                push,
                J / h,
                np.r_[np.zeros(6), lim / h],
            ]
        )
        self.work += h * torques @ ((u + v) / 2)
        self.positive += max(0.0, J @ v)
        i = 6 + self.fe
        # Resolve acceleration contribution through full coupled inertia, not direct torque.
        effects = np.linalg.solve(H, torques.T)[i]
        scap = np.zeros(len(u))
        scap[6 + np.array(self.axes)] = lim[self.axes] / h
        sc = np.linalg.solve(H, scap)[i]
        self.peak_sc = max(self.peak_sc, abs(sc))
        if t % 10 == 0:
            self.direct.append(
                [
                    t,
                    sc,
                    mus[i],
                    lim[self.fe] / h,
                    J[i] / h,
                    effects[-1],
                    *(lim[self.axes] / h),
                ]
            )
        self.worst = max(self.worst, abs(effects[-1]))
        if t % 10 == 0:
            self.rows[-1].extend(
                [mus[i], lim[self.fe] / h, J[i] / h, effects[-1], *(lim[self.axes] / h)]
            )

    def summary(self):
        return dict(
            peak_shoulder_FE=self.peak_sc,
            direct=self.direct,
            static=self.static,
            gap_mm=self.gap * 1000,
            missed=self.missed,
            positive_contact_J=self.positive,
            peak_error_J=self.error,
            peak_all_limits_FE_rad_s2=self.worst,
            shoulders={
                self.names[i]: list(v)
                for i, v in zip(self.axes, zip(self.duration, self.peak, self.total))
            },
            samples=self.rows,
        )


def run(folder, lib, sign, ms, steps=2000, source=False):
    body = Body(folder, lib, True)
    if source:
        from activation_probe import apply_source, rows

        apply_source(body.m, rows(folder))
    audit = Probe(body)
    poses = []

    def record(m, d, t, N):
        if t % 10 == 0:
            poses.append(d.qpos.copy())

    r = body.run(
        ms, True, sign != 0, steps, record, "feedback", audit=audit, push_sign=sign
    )
    return dict(
        source=source, sign=sign, ms=ms, duration=r["duration_ms"], **audit.summary()
    ), poses


if __name__ == "__main__":
    r, q = run(
        Path(sys.argv[1]),
        sys.argv[2],
        int(sys.argv[3]),
        float(sys.argv[4]),
        source="source" in sys.argv,
    )
    np.savez_compressed(sys.argv[5], qpos=q)
    print(json.dumps(r, allow_nan=False))
