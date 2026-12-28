"""Turns utilities shared by archived studies."""

import numpy as np
import torch

from motionlab.evaluation import first_violation
from motionlab.evaluation.validation import score
from motionlab.experiments.studies._shared.environment import Batch

GOALS = (60, 80, 160, 180)


SEEDS = (7, 19, 42)


def measure(path, stand_knees, goal, *, extended=False):
    with np.load(path) as data:
        h = data["metrics"]
        step, cause = first_violation(h, data["loads"])
        n = min(len(h), (step - 1) // 5)
        depth = h[:n, 2]
        knees = data["joints"][:n, 1::3] - stand_knees
        passed = score(data, goal)
        # A later repetition cannot erase a previous failure.
        cycles = 0
        for rep in passed:
            if not rep["passed"]:
                break
            cycles += 1
        hit = np.flatnonzero(depth >= goal)
        at24 = np.flatnonzero(depth >= 24)
        gap = abs(knees[:, 0] - knees[:, 1])
        down = prior = None
        brake = turn = continued = False
        if len(hit):
            k = int(hit[0])
            z = np.r_[0.0, depth]
            if k >= 9:
                down = (z[k + 1] - z[k - 4]) * 20
                prior = (z[k - 4] - z[k - 9]) * 20
                brake = prior > 0 and down <= 0.9 * prior
            for end in range(k + 1, min(n, k + 21)):
                bottom = k + np.argmax(depth[k : end + 1])
                if depth[bottom] > goal + 15:
                    break
                if (
                    depth[end] <= goal * 0.97
                    and depth[end] < depth[end - 1]
                    and np.all(knees[end] < knees[bottom])
                ):
                    turn = True
                    after_turn = end + 20
                    continued = bool(
                        after_turn < n
                        and depth[after_turn] < depth[end]
                        and np.all(knees[after_turn] < knees[end])
                    )
                    break
        return {
            "valid_ms": 10 * n,
            "peak_mm": depth.max(initial=0),
            "reached": int(bool(len(hit))),
            "brake": int(brake),
            "turn": int(turn),
            "success": int(cycles > 0),
            "cycles": cycles,
            "gap_400_deg": gap[39] if n >= 40 else None,
            "gap_24mm_deg": gap[at24[0]] if len(at24) else None,
            "down_early_mm_s": prior,
            "down_final_mm_s": down,
            "event": cause,
            **({"continued_200": int(continued)} if extended else {}),
        }


@torch.no_grad()
def response(m, raw, net, seed, arm, *, allow_unavailable=False):
    row = np.flatnonzero((raw["reset"][:, 0] == 160) & (raw["reset"][:, 1] == 0))[0]
    env = Batch(
        m,
        raw,
        seed,
        initial_rows=np.repeat(row, 3),
        ground=getattr(net, "ground_feedback", False),
    )
    live = np.ones(3, bool)
    for _ in range(30):
        held = net(env.obs())[0].clip(0, 1).numpy()
        _, done, *_ = env.step(held)
        live &= ~done
    if not live.all() or env.peak[0] >= 60:
        if allow_unavailable:
            return
        raise ValueError("No matching state at the goal switch")
    np.testing.assert_array_equal(env.obs()[0].numpy(), env.obs()[1].numpy())
    start = env.current["depth"][0]
    env.goal[1] = 60.0
    for t in range(1, 33):
        u = net(env.obs())[0].clip(0, 1).numpy()
        u[2] = held[2]
        _, done, *_ = env.step(u)
        live &= ~done
        if t not in (8, 16, 32):
            continue
        delta = env.current["depth"] - start
        yield {
            "seed": seed,
            "arm": arm,
            "ms": t * 10,
            "start_mm": start,
            "continue_mm": delta[0] if live[0] else None,
            "switch_mm": delta[1] if live[1] else None,
            "fixed_mm": delta[2] if live[2] else None,
            "difference_mm": delta[0] - delta[1] if live[:2].all() else None,
        }


def paired(tests, comparisons=("AC", "BD", "AB", "CD")):
    """Compare like conditions only, including the matched-depth denominator."""
    by_key = {(r["arm"], r["seed"], r["goal_mm"]): r for r in tests}
    for a, b in comparisons:
        for metric in (
            "gap_400_deg",
            "gap_24mm_deg",
            "valid_ms",
            "reached",
            "brake",
            "turn",
            "success",
        ):
            pairs = [
                (by_key[a, s, g][metric], by_key[b, s, g][metric])
                for s in SEEDS
                for g in GOALS
            ]
            available = np.asarray(
                [(x, y) for x, y in pairs if x is not None and y is not None]
            )
            yield {
                "first": a,
                "second": b,
                "metric": metric,
                "paired": len(available),
                "total": len(pairs),
                "mean_first": available[:, 0].mean() if len(available) else None,
                "mean_second": available[:, 1].mean() if len(available) else None,
                "second_lower": sum(y < x for x, y in available),
                "second_higher": sum(y > x for x, y in available),
            }


def _gap(row):
    gap = row["gap_400_deg"]
    return np.nan if gap is None or row["valid_ms"] < 400 else float(gap)
