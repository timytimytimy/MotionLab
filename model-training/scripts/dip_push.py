"""Signed, measured torso-impulse tests. No assistance, no change to the body or controller."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from dip_intent import IntentEnv


def scheduled(step, h):
    """Start inclusive, end exclusive. Specify timing in physical units."""
    if not np.isclose(round(0.1 / h) * h, 0.1, rtol=0, atol=1e-12):
        raise ValueError("pulse clock")
    return 2 * round(0.1 / h) <= step < 3 * round(0.1 / h)


class Pulse:
    def __init__(self, e, sign):
        self.e = e
        self.m = e.ctrl.monitor
        self.advance = self.m.original
        self.force = sign * 0.05 * self.m.mass * self.m.gravity
        self.steps = 0
        self.push = np.zeros(3)
        self.total = 0.0
        self.work = 0.0

    def step(self, m, d):
        h = m.opt.timestep
        self.push[0] = self.force if scheduled(self.steps, h) else 0.0
        if self.push[0]:
            body = m.body("torso").id
            q = np.zeros(m.nv)
            mj.mj_applyFT(m, d, self.push, np.zeros(3), d.xipos[body], body, q)
            np.testing.assert_allclose(q[:3], self.push, atol=1e-12, rtol=0)
            self.work += h * float(q @ d.qvel)
            d.qfrc_applied[:] += q
        self.advance(m, d)
        self.steps += 1

    def human_force(self, m, d, h):
        self.total += h * self.push[0]
        return self.push

    def after(self, m, d, h):
        pass


def run(folder, ms, sign):
    env = IntentEnv(ms=ms)
    try:
        env.reset(seed=7)
        body = env.env
        knee = body.session.live.knee
        if knee.equipment is not None:
            raise ValueError("unexpected equipment")
        pulse = Pulse(env, sign)
        rows = []
        impulse = 0.0
        states = [env.raw]
        commands = []
        with (
            patch.object(knee, "equipment", pulse),
            patch.object(pulse.m, "original", pulse.step),
        ):
            for _ in range(body.horizon):
                _, _, t, l, r = env.step([0.0])
                states.append(env.raw)
                commands.append(env.applied)
                if r["valid_transition"]:
                    x = r["balance"]
                    rows.append(
                        [*x, pulse.total - impulse, x[18] - (pulse.total - impulse)]
                    )
                    impulse = pulse.total
                if t or l:
                    break
        if len(rows) >= 30 and abs(impulse - 0.1 * pulse.force) > 1e-10:
            raise ValueError("pulse")
        chain = 0
        for x in rows[30:]:
            chain = (chain + 1) if x[21] else 0
        result = {
            "ms": ms,
            "valid": len(rows),
            "stop_ms": pulse.steps * ms,
            "reason": r["reason"],
            "push_N": pulse.force,
            "impulse_Ns": pulse.total,
            "work_start_J": pulse.work,
            "first": pulse.m.first,
            "stable_after": sum(x[21] for x in rows[30:]),
            "end_streak": chain,
            "peak_side_J": body.surface.peak,
            "peak_error_Ns": max(abs(x[26]) for x in rows),
            "max_slip_mm": max(x[23] for x in rows),
            "max_dx_mm": max(
                abs(x[2] - 1000 * (pulse.m.x0 - pulse.m.ground0)) for x in rows
            ),
        }
        from dip_balance import COLUMNS

        key = f"push-{sign}-{ms}"
        print(key, result, flush=True)
        result.update(
            columns=COLUMNS + ["push_Ns", "net_x_error_Ns"],
            trace=np.round(rows, 10).tolist(),
        )
        (folder / (key + ".json")).write_text(
            json.dumps(result, allow_nan=False) + "\n"
        )
        np.savez_compressed(folder / (key + ".npz"), obs=states, commands=commands)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--ms", type=float, default=0.5, choices=[0.5, 0.25])
    p.add_argument("--sign", type=int, nargs="+", choices=[-1, 0, 1], default=[-1, 1])
    a = p.parse_args()
    a.folder.mkdir(exist_ok=True, parents=True)
    for sign in a.sign:
        run(a.folder, a.ms, sign)
