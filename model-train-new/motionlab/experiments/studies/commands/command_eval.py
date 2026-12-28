"""Independent serial verification for a single muscle policy and multiple goals."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import mj, model
from motionlab.evaluation import first_violation
from motionlab.evaluation.validation import score
from motionlab.experiments.studies._shared.command import strict
from motionlab.experiments.studies._shared.conditional import code
from motionlab.experiments.studies._shared.demonstration import excitation_noise
from motionlab.experiments.studies._shared.environment import PERIOD
from motionlab.experiments.studies._shared.feedback import test
from motionlab.experiments.studies._shared.skill_model import SkillPolicy
from motionlab.experiments.studies._shared.tracking import save


def millimeters(value):
    x = float(value)
    if not np.isfinite(x) or x <= 0:
        raise ValueError("Need a finite positive command")
    return int(x) if x.is_integer() else x


def pelvis_knee(m, r):
    d = mj.MjData(m)
    heights = []
    for state in r["states"][1 : PERIOD + 1]:
        d.qpos[:] = state[: m.nq]
        mj.mj_kinematics(m, d)
        heights.append(
            [
                1000 * (d.body("femur_" + s).xpos[2] - d.body("tibia_" + s).xpos[2])
                for s in "rl"
            ]
        )
    return np.array(heights)


def describe(m, run, goal):
    cycles = score(run, goal)
    first = cycles[0]
    ok = [strict(c, goal) for c in cycles]
    count = next((i for i, hit in enumerate(ok) if not hit), len(ok))
    h = run["metrics"][:PERIOD]
    peak = int(h[:, 2].argmax())
    heights = pelvis_knee(m, run)
    step, failure = first_violation(run["metrics"], run["loads"])
    k = min((step - 1) // 5, len(h))
    return dict(
        goal_mm=millimeters(goal),
        first_passed=int(first["passed"]),
        accurate=int(ok[0]),
        consecutive=count,
        first_peak_mm=first["depth_mm"],
        valid_peak_mm=h[:k, 2].max(initial=0),
        first_error_mm=first["depth_mm"] - goal,
        bottom_ms=(peak + 1) * 10,
        hold_mm=abs(h[-50:, 2]).max(),
        hold_speed=first["return_speed_mm_s"],
        knee_return_deg=first["end_knee_error_deg"],
        drift_mm=first["horizontal_mm"],
        foot_mm=first["foot_mm"],
        min_foot_N=first["min_foot_N"],
        max_other_N=float(run["loads"][:PERIOD, :, 2].max()),
        excess_deg=first["independent_excess_deg"],
        coupled_deg=run["coupled_deg"][:PERIOD].max(),
        coupled_mm=run["coupled_mm"][:PERIOD].max(),
        hip_above_knee_R_mm=heights[peak, 0],
        hip_above_knee_L_mm=heights[peak, 1],
        lowest_bilateral_gap_mm=heights.max(1).min(),
        first_violation_ms=2 * step if failure else "",
        violation=failure,
        **{
            k: v
            for k, v in zip(
                ("hip_R", "knee_R", "ankle_R", "hip_L", "knee_L", "ankle_L"),
                first["peak_angles"],
                strict=True,
            )
        },
    )


@torch.no_grad()
def noise_check(m, x, net, g, run, n, seed, blind):
    # Add independently generated execution errors after prediction. No teacher.
    for idx in range(1, n + 1):
        errors = excitation_noise([idx], PERIOD, seed)[:, 0]
        for closed in [True, False] if blind else [True]:
            it = iter(enumerate(errors))

            def act(obs, it=it, closed=closed):
                i, noise = next(it)
                y = (
                    net.act(obs, code(g)).clamp(0, 1).double()
                    if closed
                    else torch.from_numpy(run["u"][i])
                )
                return y + torch.from_numpy(noise)

            trial = test(m, x, act, 1)
            row = score(trial, g)[0]
            yield {
                "goal": g,
                "case": idx,
                "closed": int(closed),
                "completion": int(row["passed"]),
                "controlled": int(
                    score(trial, 0.01)[0]["passed"]
                    and row["independent_excess_deg"] == 0
                ),
                "on_target": int(strict(row, g)),
                "depth": row["depth_mm"],
                "excess": row["independent_excess_deg"],
            }


def verify(
    web,
    weight,
    out,
    goals=(120, 140, 160, 130, 150),
    reps=3,
    count=0,
    seed=81379,
    blind=False,
    noise_goals=None,
):
    if (
        reps <= 0
        or count < 0
        or len(goals) != len(set(goals))
        or len(goals) == 0
        or not all(np.isfinite(g) and g > 0 for g in goals)
    ):
        raise ValueError("Invalid goals, repetitions or noise count")
    if noise_goals is None:
        noise_goals = goals
    if not set(noise_goals).issubset(goals):
        raise ValueError("Verify each noise goal without disturbances first")
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    net = SkillPolicy.load(weight)
    with np.load(web, allow_pickle=False) as w:
        m = model()
        x = stand_state(m, w)
    saved = {
        "sha256": hashlib.sha256(weight.read_bytes()).hexdigest(),
        "mujoco": mj.__version__,
        "goals": goals,
        "reps": reps,
        "tests": count,
        "noise_goals": noise_goals if count else [],
        "seed": seed,
        "blind": blind,
    }
    (out / "verified.json").write_text(json.dumps(saved, indent=2))
    rows = []
    episodes = []
    for g in goals:
        r = test(m, x, lambda obs, g=g: net.act(obs, code(g)), reps)
        np.savez_compressed(out / f"{g}.npz", **r)
        rows.append(describe(m, r, g))
        for step in score(r, g):
            step.pop("peak_angles")
            episodes.append(dict(goal=g, accurate=int(strict(step, g)), **step))
        print(
            g,
            round(rows[-1]["first_peak_mm"], 3),
            rows[-1]["consecutive"],
            rows[-1]["violation"],
            flush=True,
        )
    save(out / "nominal.csv", rows)
    save(out / "repetitions.csv", episodes)
    if count:
        results = []
        for g in noise_goals:
            with np.load(out / f"{g}.npz") as data:
                run = dict(data)
            if blind and len(run["u"]) < PERIOD:
                raise ValueError(
                    "Blind playback requires an untruncated nominal first period"
                )
            results.extend(noise_check(m, x, net, g, run, count, seed, blind))
            save(out / "noise.csv", results)
            print("excitation cases", g, count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("web", "weight", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--goals", type=millimeters, nargs="+", default=[120, 140, 160, 130, 150]
    )
    p.add_argument("--reps", type=int, default=3)
    p.add_argument(
        "--noise-goals",
        type=millimeters,
        nargs="+",
        help="Subset of --goals to perturb. Default is all.",
    )
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--seed", type=int, default=81379)
    p.add_argument("--blind", action="store_true")
    verify(**vars(p.parse_args()))
