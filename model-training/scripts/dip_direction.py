"""Match actual per-window excitation RMS between two directions with / without standing feedback."""

import argparse
import json
from pathlib import Path

import numpy as np
from dip_feedback import target
from muscle_qp import allocate
from rib_backward import DiscreteTrial
from stand_regulate import Controller
from stand_residual import odds


def bounded(base, direction, length):
    if (
        not np.all((0 <= base) & (base <= 1))
        or not np.isfinite(direction).all()
        or not (0 < length < np.inf)
    ):
        raise ValueError("invalid match")

    def step(a):
        return np.clip(base + a * direction, 0, 1) - base

    hi = 1.0
    for _ in range(30):
        if np.linalg.norm(step(hi)) >= length:
            break
        hi *= 2
    else:
        raise ValueError("insufficient range")
    lo = 0.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if np.linalg.norm(step(mid)) < length:
            lo = mid
        else:
            hi = mid
    delta = step(hi)
    if abs(np.linalg.norm(delta) - length) > 1e-10:
        raise ValueError("match")
    return delta


def run(e, folder, seed=7, fixed=False, *, hold=False):
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    policy = PPO(
        "MlpPolicy",
        e,
        n_steps=16,
        batch_size=16,
        n_epochs=1,
        device="cpu",
        seed=seed,
        policy_kwargs={"net_arch": [64, 64], "log_std_init": -3},
    )
    before = [p.detach().clone() for p in policy.policy.parameters()]
    probes = []
    results = {}
    cases = [(fb, mode) for fb in (True, False) for mode in ("sample", "synergy")]
    if fixed and hold:
        raise ValueError("choose one matching protocol")
    if fixed:
        cases.extend([(True, "fixed"), (False, "fixed")])
    for feedback, mode in cases:
        key = ("feedback-" if feedback else "open-") + mode
        o, _ = e.reset(seed=7 if hold else seed)
        c = Controller(e)
        if not probes:
            end = target(e, c)[0]
            b = e.session.cache["reset"][1]
            ids = [
                b.names.index(k + "_" + s)
                for k in ("hip_flexion", "knee_angle", "ankle_angle")
                for s in "rl"
            ]
            desired = np.zeros(84)
            desired[ids] = (end[ids] - c.goal[ids]) / c.span[ids]
            coordinated = allocate(c.A, c.A @ c.base + desired, c.base) - c.base
        rows = []
        alignment = []
        states = [o]
        commands = []
        for i in range(30):
            response = c.action(e.fk) if feedback else np.zeros_like(c.base)
            base = c.base + response
            if key == "feedback-sample":
                if hold and i:
                    delta = bounded(base, probes[0], np.linalg.norm(probes[0]))
                else:
                    a = policy.predict(o, deterministic=False)[0]
                    delta = odds(base, a) - base
                probes.append(delta.copy())
            else:
                delta = bounded(
                    base,
                    coordinated
                    if mode == "synergy"
                    else probes[0 if hold or mode == "fixed" else i],
                    np.linalg.norm(probes[i]),
                )
            u = response + delta
            o, _, t, l, r = e.step(u)
            states.append(o)
            commands.append(u)
            if r["valid_transition"]:
                np.testing.assert_allclose(e.last - base, delta, atol=1e-12, rtol=0)
                if hold:
                    desired = coordinated if mode == "synergy" else probes[0]
                    actual = e.last - base
                    alignment.append(
                        float(
                            (actual @ desired)
                            / (np.linalg.norm(actual) * np.linalg.norm(desired))
                        )
                    )
                rows.append(
                    [
                        10 * (i + 1),
                        1000 * (e.z0 - e.com[2]),
                        np.degrees(r["knee"]),
                        np.sqrt(np.mean((e.last - base) ** 2)),
                        np.sqrt(np.mean((e.last - c.base) ** 2)),
                        r["support_N"],
                        1000 * r["slip_m"],
                        response @ delta / (delta @ delta),
                    ]
                )
            if t or l:
                break
        if key == "feedback-sample" and len(rows) != 30:
            raise ValueError("incomplete donor")
        report = {
            "valid": len(rows),
            "stop_ms": e.session.clock.steps * 1000 * e.m.opt.timestep,
            "reason": r["reason"] if t or l else "probe_end",
            "peak_drop_mm": max(x[1] for x in rows),
            "last": rows[-1],
            "peak_side_J": e.surface.peak,
        }
        if hold:
            report["cosine"] = alignment
        print(key, report, flush=True)
        results[key] = report | {"trace": np.round(rows, 10).tolist()}
        np.savez_compressed(folder / (key + ".npz"), obs=states, commands=commands)
    if not all(
        torch.equal(p, q)
        for p, q in zip(before, policy.policy.parameters(), strict=True)
    ):
        raise ValueError("policy changed")
    for row in zip(*(r["trace"] for r in results.values())):
        if np.ptp([x[3] for x in row]) > 1e-9:
            raise ValueError("amplitude")
    return {
        "ms": e.m.opt.timestep * 1000,
        "seed": seed,
        **({"hold": True, "reset_seed": 7} if hold else {}),
        "columns": [
            "ms",
            "drop_mm",
            "knee_deg",
            "perturbation_rms",
            "total_rms",
            "support_N",
            "slip_mm",
            "feedback_projection",
        ],
        "runs": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--ms", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--fixed",
        action="store_true",
        help="also hold the first random direction for all 30 windows",
    )
    p.add_argument(
        "--hold-seeds",
        type=int,
        nargs="+",
        help="constant norm and fixed direction, separate folder per policy seed",
    )
    a = p.parse_args()
    if a.hold_seeds and (a.fixed or a.seed != 7):
        p.error("--hold-seeds defines its own protocol")
    a.folder.mkdir(parents=True, exist_ok=True)
    e = DiscreteTrial(posture="girdle", task="dip", horizon=150, ms=a.ms)
    try:
        for seed in a.hold_seeds or [a.seed]:
            out = a.folder / f"seed-{seed}" if a.hold_seeds else a.folder
            out.mkdir(exist_ok=True)
            (out / "directions.json").write_text(
                json.dumps(
                    run(e, out, seed, a.fixed, hold=bool(a.hold_seeds)), allow_nan=False
                )
                + "\n"
            )
    finally:
        e.close()
