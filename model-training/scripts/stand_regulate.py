"""Development standing control. Only the 438 excitation channels are actuated."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from body_rollout import arms
from muscle_qp import allocate
from rib_native import RibTrial
from squat_env import SquatEnv


class Recruitment:
    def __init__(self, e):
        b, ex, ref, *_ = e.session.cache["reset"]
        m = e.m
        j = e.session.live.joint
        d = mj.MjData(m)
        d.qpos[:] = ref.qpos
        q = {n: d.joint(n).qpos[0] for n in ex.names}
        B = ex.forward(d, q)
        b.routes.apply(m, d)
        R = np.vstack([arms(m, d, B)[b.ids], j.matrix(m, d) @ B])
        base = e.bias
        maxima = np.r_[
            b.case.t["fmax"],
            [a.getMaxIsometricForce() for a, _ in e.session.live.drive.parts],
        ]
        moments = R.T * maxima
        span = np.ptp(b.ranges, axis=1)
        capacity = np.abs(moments).sum(1)
        if (
            moments.shape != (84, 438)
            or not np.all((span > 0) & (capacity > 0))
            or list(ex.names) != list(b.ex.names)
        ):
            raise ValueError("axis layout")
        self.position = [m.joint(n).qposadr[0] for n in ex.names]
        self.speed = [m.joint(n).dofadr[0] for n in ex.names]
        self.goal = ref.qpos[self.position].copy()
        self.A = moments / np.where(capacity > 0, capacity, 1)[:, None]
        self.span = span
        self.capacity = capacity
        self.mapping = B.copy()
        self.base = base


class Controller(Recruitment):
    def action(self, d):
        delta = (
            self.goal - d.qpos[self.position] - 0.04 * d.qvel[self.speed]
        ) / self.span
        return allocate(self.A, self.A @ self.base + delta, self.base) - self.base


def run(folder, ms, contact, elastic=False, backward=False, discrete=False):
    from rib_backward import BackwardTrial, DiscreteTrial

    backward = backward or discrete
    elastic = elastic or backward
    from rib_elastic import ElasticTrial

    if elastic and not contact:
        raise ValueError("incompatible alternatives")
    variant = (
        DiscreteTrial
        if discrete
        else BackwardTrial
        if backward
        else ElasticTrial
        if elastic
        else RibTrial
        if contact
        else SquatEnv
    )
    env = variant(posture="girdle", ms=ms, horizon=150)
    try:
        o, _ = env.reset(seed=7)
        ctrl = Controller(env)
        obs = [o]
        actions = []
        rows = []
        worst_momentum = slip = 0
        knee = env.session.live.knee
        for i in range(150):
            u = ctrl.action(env.fk)
            o, _, end, cut, info = env.step(u)
            obs.append(o)
            actions.append(u)
            if info["valid_transition"]:
                worst_momentum = max(worst_momentum, abs(info["momentum_error_Ns"]))
                slip = max(slip, info["slip_m"] * 1000)
                rows.append(
                    [
                        10 * (i + 1),
                        int(info["stable"]),
                        *env.session.clock.gaps,
                        1000 * (env.com[2] - env.z0),
                        info["support_N"],
                        np.max(abs(u)),
                        *np.degrees(
                            [
                                env.fk.joint(k + "_" + s).qpos[0]
                                for k in ("knee_angle", "elbow_flex", "cmc_flexion")
                                for s in "lr"
                            ]
                        ),
                    ]
                )
            if end or cut:
                break
        contacts = env.surface.rows if contact else []
        key = f"feedback-{ms}-{'native' if contact else 'bare'}"
        report = {
            "ms": ms,
            "native": contact,
            "valid": len(rows),
            "stable": sum(v[1] for v in rows),
            "terminal_streak": env.lock,
            "stop_ms": env.session.clock.steps * ms,
            "reason": info["reason"],
            "completed_stand": bool(
                cut and info["valid_transition"] and env.lock == 150
            ),
            "min_mm": env.session.clock.rib_gap.minimum.tolist(),
            "peak_N": max((x[3] for x in contacts), default=0),
            "net_work_J": sum(v * f * ms * 0.001 for t, s, g, f, v in contacts),
            "solver_max": np.max(np.abs(knee.rows), axis=0)[:3].tolist(),
            "momentum_Ns": worst_momentum,
            "slip_mm": slip,
            "columns": [
                "ms",
                "stable",
                "left_mm",
                "right_mm",
                "delta_z_mm",
                "support_N",
                "max_delta_excitation",
                "knee_l_deg",
                "knee_r_deg",
                "elbow_l_deg",
                "elbow_r_deg",
                "cmc_l_deg",
                "cmc_r_deg",
            ],
        }
        if elastic:
            key = f"feedback-{ms}-elastic"
            report["native"] = False
            report["elastic"] = True
            if backward:
                report["backward"] = True
                key = f"feedback-{ms}-backward"
            if discrete:
                key = f"feedback-{ms}-discrete"
                report.update(
                    discrete=True,
                    peak_positive_side_J=env.surface.peak,
                    refinements=env.surface.refinements,
                )
            if info["valid_transition"]:
                report.update(env.surface.work(env.session.clock.gaps))
        print(report, flush=True)
        np.savez_compressed(folder / (key + ".npz"), obs=obs, commands=actions)
        report["trajectory"] = np.round(rows, 6).tolist()
        (folder / (key + ".json")).write_text(
            json.dumps(report, allow_nan=False) + "\n"
        )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--ms", type=float, nargs="+", default=[0.5, 0.25])
    p.add_argument("--bare", action="store_true")
    options = p.add_mutually_exclusive_group()
    options.add_argument("--elastic", action="store_true")
    options.add_argument("--backward", action="store_true")
    options.add_argument("--discrete", action="store_true")
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    for ms in a.ms:
        run(a.folder, ms, not a.bare, a.elastic, a.backward, a.discrete)
