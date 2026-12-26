"""Audit synchronized substeps, without fabricating a depth or heel calibration."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np


def summarize(samples):
    a = np.array(samples)
    if a.ndim != 2 or a.shape[1] != 7 or not len(a) or not np.isfinite(a).all():
        raise ValueError("invalid samples")
    return {
        "min_rear_N": a[:, 1].min(),
        "min_N": a[:, 0].min(),
        "avg_N": a[:, 0].mean(),
        "last_N": a[-1, 0],
        "unloaded": int((a[:, 0] <= 0).sum()),
        "rear_missing": int((a[:, 1] <= 0).sum()),
        "last_rear_N": a[-1, 1],
        "max_move_mm": a[:, 2].max(),
        "hip_peak_rad": a[:, 3].max(),
        "knee_peak_rad": a[:, 4].max(),
        "torso_peak_rad_s": a[:, 5].max(),
        "floor_peak_mm": a[:, 6].max(),
    }


def with_support(interval, rows, *, tick, steps, min_total_N, min_rear_N):
    """Only veto an externally calibrated 100 Hz interval, never override a failed flag."""
    if (
        len(rows) != 2
        or {r["side"] for r in rows} != {"r", "l"}
        or steps <= 0
        or tick <= 0
    ):
        raise ValueError("pair")
    if (
        min_total_N <= 0
        or min_rear_N <= 0
        or not np.isfinite([min_total_N, min_rear_N]).all()
    ):
        raise ValueError("threshold")
    by_side = {r["side"]: r for r in rows}
    feet = []
    for side, prior in zip("lr", interval.feet, strict=True):
        r = by_side[side]
        if (
            r["tick"] != tick
            or r["n"] != steps
            or not np.isfinite([r["min_N"], r["min_rear_N"]]).all()
            or type(prior) is not bool
        ):
            raise ValueError("clock or value")
        feet.append(
            bool(prior and r["min_N"] >= min_total_N and r["min_rear_N"] >= min_rear_N)
        )
    return replace(interval, feet=tuple(feet))


class Clock:
    def __init__(self):
        self.rows = []
        self.start = {}
        self.steps = 0
        self.pending = False
        self.interval = {k: [] for k in "rl"}

    def configure(self, m):
        from contact_ports import Ports

        h = m.opt.timestep
        self.n = round(0.01 / h)
        if self.n <= 0 or abs(self.n * h - 0.01) > 1e-12:
            raise ValueError("window")
        self.floor = m.geom("floor").id
        self.ids = {
            side: {
                i
                for i in range(m.ngeom)
                if m.geom_contype[i]
                and m.body(m.geom_bodyid[i]).name in ("calcn_" + side, "toes_" + side)
            }
            for side in "rl"
        }
        self.ports = Ports(
            m, {side: (ids, {self.floor}) for side, ids in self.ids.items()}
        )

    def before(self, ex, d, t):
        import mujoco as mj

        m = ex.m
        h = m.opt.timestep
        if (
            self.pending
            or abs(t * 0.001 - d.time) > 1e-10
            or abs(d.time - self.steps * h) > 1e-10
        ):
            raise ValueError("clock")
        if not self.steps:
            self.configure(m)
        self.pending = True
        self.data = {}
        v = np.zeros(6)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, m.body("torso").id, v, 0)
        for side in "rl":
            heel = d.body("calcn_" + side)
            xy = heel.xpos[:2]
            self.start.setdefault(side, xy.copy())
            move = 1000 * np.linalg.norm(xy - self.start[side])
            self.data[side] = (
                move,
                abs(d.joint("hip_flexion_" + side).qpos[0]),
                abs(d.joint("knee_angle_" + side).qpos[0]),
                np.linalg.norm(v[:3]),
            )

    def after(self, m, d, t):
        import mujoco as mj

        if not self.pending or abs(d.time - t * 0.001 - m.opt.timestep) > 1e-10:
            raise ValueError("phase")
        self.pending = False
        self.steps += 1
        self.ports.observe(d)
        total = dict.fromkeys("rl", 0.0)
        rear = total.copy()
        depth = total.copy()
        for i, c in enumerate(d.contact):
            if self.floor not in c.geom or c.efc_address < 0:
                continue
            g = c.geom2 if c.geom1 == self.floor else c.geom1
            side = next((k for k in "rl" if g in self.ids[k]), None)
            if side is None:
                if getattr(self, "end_on_contact", False):
                    self.reason = "nonfoot_contact:" + m.body(m.geom_bodyid[g]).name
                    continue
                raise ValueError("foreign support")
            force = np.zeros(6)
            mj.mj_contactForce(m, d, i, force)
            z = (1 if c.geom1 == self.floor else -1) * (
                force[:3] @ c.frame.reshape(3, 3)
            )[2]
            total[side] += z
            depth[side] = max(depth[side], -1000 * c.dist)
            axis = d.body("calcn_" + side).xmat.reshape(3, 3)[:, 0]
            if axis @ (c.pos - d.joint("ankle_angle_" + side).xanchor) < 0:
                rear[side] += z
        for i, side in enumerate("rl"):
            np.testing.assert_allclose(
                total[side], self.ports.last[i, 2], atol=1e-8, rtol=0
            )
            self.interval[side].append(
                (total[side], rear[side], *self.data[side], depth[side])
            )
        if self.steps % self.n == 0:
            impulse, mean, _ = self.ports.result(self.n)
            for i, side in enumerate("rl"):
                r = summarize(self.interval[side])
                np.testing.assert_allclose(r["avg_N"], mean[i, 2], atol=1e-8, rtol=0)
                self.rows.append(
                    dict(
                        tick=self.steps // self.n,
                        side=side,
                        n=self.n,
                        impulse_Ns=impulse[i, 2],
                        **r,
                    )
                )
                self.interval[side].clear()
            self.ports.reset()

    def finish(self, count):
        if self.pending or len(self.rows) != 2 * count or self.steps != count * self.n:
            raise ValueError("incomplete")
        return self.rows


def probe(folder, lib, ms):
    from joint_start import Joint
    from native_contact import native
    from shoulder_seed import Transfer

    clock = Clock()
    native(
        folder,
        lib,
        ms,
        "elliptic",
        100,
        Joint(folder),
        joint_start=True,
        initial_pose=Transfer(folder, chart="source"),
        preserve_chart=True,
        before_step=clock.before,
        observer=clock.after,
    )
    return clock.finish(10)


if __name__ == "__main__":
    from native_report import save

    folder, lib, dest, ms = sys.argv[1:]
    save(Path(dest), "support_" + ms, probe(Path(folder), lib, float(ms)))
