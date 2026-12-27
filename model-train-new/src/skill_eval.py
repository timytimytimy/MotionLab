"""From-standing paired evaluations for experiment 10. No reference or action noise."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bilateral import SharedAgent
from coach_eval import read_info, turn_rows
from compare import save
from environment import Batch
from learn import assess
from network import Agent, synergy
from physics import model
from report import Attempt, first_violation, replay
from skill_plot import GROUPS, render
from validation import score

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


@torch.no_grad()
def evaluate(source, branch, out):
    out.mkdir(parents=True, exist_ok=True)
    m = model()
    curves, tests, probes, training = [], [], [], []
    knees = np.array([m.joint(f"knee_angle_{s}").qposadr[0] for s in "rl"])
    roots = [source / str(s) for s in SEEDS]
    for seed, root in zip(SEEDS, roots, strict=True):
        raw = dict(np.load(root / "web.npz"))
        stand = np.degrees(raw["stand"][knees])
        for arm in GROUPS:
            folder = root / arm
            info = read_info(root, arm)
            if (
                info["seed"],
                info["steps"],
                info["updates"],
                info["skill"],
                info["exploration"],
            ) != (seed, 40960, 32, arm, "independent"):
                raise ValueError(f"Unmatched run {folder}")
            net = Agent(synergy(m, raw["stand"]))
            if arm in "CD":
                net = SharedAgent(m, net)
            weights = torch.load(
                folder / "final.pt", map_location="cpu", weights_only=True
            )
            net.load_state_dict(weights)
            net.eval()
            if arm == "A":
                baseline = torch.load(
                    branch / str(seed) / "A/final.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                if not all(torch.equal(weights[k], v) for k, v in baseline.items()):
                    raise ValueError(
                        "A did not reproduce the original training baseline"
                    )
            for row in map(
                json.loads, (folder / "train.jsonl").read_text().splitlines()
            ):
                training.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        **{
                            k: row[k]
                            for k in (
                                "step",
                                "loss",
                                "actor_loss",
                                "critic_loss",
                                "pred_loss",
                                "intent_loss",
                                "reward",
                                "kl",
                                "applied_step_fraction",
                                "failures",
                                "partial_success",
                            )
                        },
                    }
                )
            for j in range(4, 33, 4):
                tag = "final" if j == 32 else f"step{j}"
                curves.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        "steps": j * 1280,
                        "goal_mm": 160,
                        **measure(folder / f"{tag}.npz", stand, 160),
                    }
                )
            probes.extend(response(m, raw, net, seed, arm))
            for goal in GOALS:
                tag = f"{seed}_{arm}_{goal}"
                assess(net, m, raw, goal, out, tag)
                result = measure(out / f"{tag}.npz", stand, goal)
                if goal == 160 and any(result[k] != curves[-1][k] for k in result):
                    raise ValueError(
                        "Independent rerun disagreed with training evaluation"
                    )
                tests.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        "steps": info["steps"],
                        "goal_mm": goal,
                        **result,
                    }
                )
    for key, rows in (
        ("training", training),
        ("curves", curves),
        ("standing", tests),
        ("pairs", list(paired(tests))),
        ("switch", probes),
        ("turns", list(turn_rows(roots, GROUPS))),
    ):
        save(out / f"skill-{key}.csv", rows)
    render(out, curves, tests)
    replay(
        [Attempt(out / f"7_{a}_60.npz", 60) for a in GROUPS],
        out,
        ("A 原网络原奖", "B 原网络新奖", "C 共享腿原奖", "D 共享腿新奖"),
        search=True,
        policy_comparison=True,
        caption="种子 7    /    从站立独立控制    /    虚线为目标深度    /    首次失稳时停帧    /    末帧保持仅供对照",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("branch", type=Path)
    p.add_argument("out", type=Path)
    torch.set_num_threads(1)
    evaluate(**vars(p.parse_args()))
