"""Attempt the existing dip task with two static endpoints, no imposed motion."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from rib_backward import BackwardTrial, DiscreteTrial
from scipy.optimize import least_squares
from stand_regulate import Controller


def target(e, c, *, free_pitch=False, trunk_delta=None):
    m = e.m
    _, ex, ref, *_ = e.session.cache["reset"]
    d = mj.MjData(m)
    d.qpos[:] = ref.qpos
    pose = dict(zip(ex.names, c.goal, strict=True))
    axes = ("hip_flexion", "knee_angle", "ankle_angle")

    def residuals(x):
        if len(x) == 4:
            from scipy.spatial.transform import Rotation

            origin = Rotation.from_quat(ref.qpos[[4, 5, 6, 3]])
            d.qpos[3:7] = np.roll(
                (Rotation.from_rotvec([0, x[3], 0]) * origin).as_quat(), 1
            )
        for key, q in zip(axes, x[:3], strict=True):
            for side in "lr":
                pose[key + "_" + side] = q
        ex.forward(d, pose)
        feet = (
            np.array(
                [d.body(k + "_" + s).xpos for k in ("calcn", "toes") for s in "lr"]
            )
            .reshape(2, 2, 3)
            .mean(1)
        )
        return np.r_[(d.subtree_com[1] - feet.mean(0))[[0, 2]], feet[1, 2] - feet[0, 2]]

    base = residuals([pose[k + "_r"] for k in axes])
    desired = base - [0, e.goal, 0]
    sol = least_squares(
        lambda x: residuals(x) - desired,
        np.radians([25, 40, 15]),
        bounds=np.array([m.joint(k + "_r").range for k in axes]).T,
    )
    err = max(abs(residuals(sol.x) - desired))
    if free_pitch:
        from scipy.optimize import minimize

        observed = sol.x.copy()
        fixed_error = residuals(observed) - desired
        limits = np.array([m.joint(k + "_r").range for k in axes])
        start = np.array([c.goal[ex.names.index(k + "_r")] for k in axes])
        span = limits[:, 1] - start
        if min(span) <= 0:
            raise ValueError("joint span")

        def loss(x):
            # Fraction of available flexion, plus a right-angle scale for global pitch.
            return float(
                np.sum(((x[:3] - start) / span) ** 2) + (x[3] / (np.pi / 2)) ** 2
            )

        sol = minimize(
            loss,
            np.r_[observed, 0.0],
            method="SLSQP",
            bounds=[*limits, (-np.pi / 2, np.pi / 2)],
            constraints={"type": "eq", "fun": lambda x: residuals(x) - desired},
            options={"ftol": 1e-12, "maxiter": 100},
        )
        if trunk_delta is not None:
            sol = least_squares(
                lambda x: residuals(np.r_[x, trunk_delta]) - desired,
                observed,
                bounds=limits.T,
            )
            sol.x = np.r_[sol.x, trunk_delta]
        err = max(abs(residuals(sol.x) - desired))
        if not sol.success or err > 1e-5:
            raise ValueError((sol.message, err))
        return (
            np.array([pose[k] for k in ex.names]),
            {
                "fixed_deg": np.degrees(observed).tolist(),
                "fixed_error_mm": (1000 * fixed_error).tolist(),
                "limits_deg": np.degrees(limits).tolist(),
                "free_deg": np.degrees(sol.x).tolist(),
                "max_error_mm": 1000 * err,
            },
            float(sol.x[-1]),
        )
    if not sol.success or err > 1e-5:
        raise ValueError((sol.x, err))
    print("target", np.degrees(sol.x), err, flush=True)
    return np.array([pose[k] for k in ex.names]), np.degrees(sol.x).tolist(), float(err)


def run(dest, ms, discrete=False):
    variant = DiscreteTrial if discrete else BackwardTrial
    e = variant(posture="girdle", task="dip", ms=ms, horizon=150)
    try:
        o, _ = e.reset(seed=7)
        c = Controller(e)
        start = c.goal.copy()
        end, angles, err = target(e, c)
        data = []
        obs = [o]
        commands = []
        for i in range(e.horizon):
            # One second out and back. Reserve the last 50 windows for recovery.
            w = np.sin(np.pi * min((i + 1) / 100, 1)) ** 2
            c.goal = start + w * (end - start)
            a = c.action(e.fk)
            o, _, t, l, r = e.step(a)
            commands.append(a)
            obs.append(o)
            if r["valid_transition"]:
                data.append(
                    [
                        e.elapsed * 10,
                        w,
                        (e.z0 - e.com[2]) * 1000,
                        *np.degrees(
                            [e.fk.joint("knee_angle_" + s).qpos[0] for s in "rl"]
                        ),
                        r["support_N"],
                        r["slip_m"] * 1000,
                        r["momentum_error_Ns"],
                        int(r["bottom"]),
                        int(r["stable"]),
                    ]
                )
            if t or l:
                break
        report = {
            "ms": ms,
            "goal_mm": e.goal * 1000,
            "target_hip_knee_ankle_deg": angles,
            "ik_error_m": err,
            "valid": len(data),
            "stop_ms": e.session.clock.steps * ms,
            "reason": r["reason"],
            "bottom": e.bottom,
            "success": r["success"],
            "peak_drop_mm": max(x[2] for x in data),
            "last_lock": e.lock,
        }
        if discrete and r["valid_transition"]:
            report.update(e.surface.work(e.session.clock.gaps))
            report["peak_positive_side_J"] = e.surface.peak
        print(report, flush=True)
        report.update(
            columns=[
                "ms",
                "fraction",
                "drop_mm",
                "right_deg",
                "left_deg",
                "support_N",
                "slip_mm",
                "momentum_Ns",
                "bottom",
                "stable",
            ],
            trace=np.round(data, 8).tolist(),
        )
        key = f"dip-{ms}" + ("-discrete" if discrete else "")
        (dest / (key + ".json")).write_text(json.dumps(report, allow_nan=False) + "\n")
        np.savez_compressed(dest / (key + ".npz"), obs=obs, commands=commands)
    finally:
        e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--ms", type=float, nargs="+", default=[0.5, 0.25])
    p.add_argument("--discrete", action="store_true")
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    for ms in a.ms:
        run(a.dest, ms, a.discrete)
