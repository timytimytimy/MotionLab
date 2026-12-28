"""Paired search metrics, independent muscle-command replay and entry-state audit."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from motionlab.evaluation import first_violation
from motionlab.experiments.studies._shared.optim import assess
from motionlab.experiments.studies._shared.replay import Attempt, replay
from motionlab.experiments.studies._shared.tracking import save
from motionlab.experiments.studies.recovery.recovery import (
    LEVELS,
    POPULATION,
    ROUNDS,
    STEPS,
    WINDOWS,
    load,
    priority,
)
from motionlab.experiments.studies.recovery.recovery_plot import motion, render
from motionlab.experiments.studies.recovery.search_replay import RecordedPrefix


def read(path):
    with path.open() as fd:
        return [
            {k: v if k == "arm" else (float(v) if v else None) for k, v in row.items()}
            for row in csv.DictReader(fd)
        ]


def describe(records):
    a = records[0]
    key = lambda r: priority(r, a["goal_mm"])
    best = max(records, key=key)
    enough = [r for r in records if r["reached"]]
    return {
        **{k: int(a[k]) for k in ("seed", "goal_mm", "level")},
        "arm": a["arm"],
        "candidates": len(records),
        "steps": len(records) * STEPS,
        "valid_steps": int(sum(r["valid_steps"] for r in records)),
        "valid_640": sum(r["valid_steps"] == STEPS for r in records),
        "reached": len(enough),
        "reached_extending": sum(r["min_extension"] > 0 for r in enough),
        "reached_up": sum(int(r["upward"]) for r in enough),
        "reached_up_speed": sum(r["up_mm_s"] > 0 for r in enough),
        "qualified": int(sum(r["qualified"] for r in records)),
        "mean_delta_sq": np.mean([r["delta_sq"] for r in records]),
        "best_valid_ms": int(best["valid_steps"] * 10),
        "best_peak_mm": best["peak_mm"],
        "best_rise_mm": best["rise_mm"],
        "best_end_up_mm_s": best["up_mm_s"],
        "best_gen": int(best["generation"]),
        "best_candidate": int(best["candidate"]),
    }


def summary(path, out):
    all_rows, table, common, timing = [], [], [], []
    for file in sorted(path.glob("*_*/search.csv")):
        rows = read(file)
        all_rows.extend(rows)
        common.extend(read(file.parent / "common.csv"))
        for arm in WINDOWS:
            group = [r for r in rows if r["arm"] == arm]
            assert len(group) == ROUNDS * POPULATION
            table.append(describe(group))
    if len(common) != 15 or len({(r["seed"], r["goal_mm"]) for r in common}) != 7:
        raise ValueError("Expected all 15 preselected crossings from seven approaches")
    for t in (80, 160, 240, 320):
        records = read(path / "timing" / f"after{t}.csv")
        assert len(records) == ROUNDS * POPULATION
        timing.append(describe(records))
    save(out / "recovery-common.csv", common)
    save(out / "recovery-pairs.csv", table)
    save(out / "recovery-timing.csv", timing)
    render(out, all_rows)
    for arm in WINDOWS:
        group = [r for r in table if r["arm"] == arm]
        print(
            arm,
            {
                k: sum(r[k] for r in group)
                for k in (
                    "steps",
                    "valid_steps",
                    "valid_640",
                    "reached",
                    "reached_extending",
                    "reached_up",
                    "reached_up_speed",
                    "qualified",
                )
            },
            "mean_ms",
            np.mean([r["best_valid_ms"] for r in group]),
            "mean_delta_sq",
            np.mean([r["mean_delta_sq"] for r in group]),
        )


def entry(meta, root):
    r, l = root.start_knee
    return {
        **meta,
        "start_ms": root.start["age"] * 10,
        "start_mm": root.depth,
        "down_mm_s": root.speed,
        "right_deg": r,
        "left_deg": l,
        "gap_deg": abs(r - l),
    }


@torch.no_grad()
def check(source, path, out):
    starts, audited = [], []
    for seed in (7, 19, 42):
        m, raw, net, walk = load(source / str(seed), seed)
        for level in LEVELS:
            for root in walk.roots[level]:
                goal = int(root.start["goal"])
                lane = int(np.flatnonzero(walk.goals == goal)[0])
                start = int(root.start["age"])
                before = torch.stack(walk.commands)[:start, lane]
                tag = f"{seed}_{goal}_{level}"
                meta = {"seed": seed, "goal_mm": goal, "level": level}
                starts.append(entry(meta, root))
                arms = [(tag, k) for k in ("common", *WINDOWS)]
                if tag == "42_60_40":
                    arms.extend(
                        ("timing", k)
                        for k in (
                            "prior",
                            "after80",
                            "after160",
                            "after240",
                            "after320",
                        )
                    )
                for folder, arm in arms:
                    with np.load(path / folder / f"{arm}.npz") as trial:
                        actions = torch.from_numpy(trial["u"])
                        trace = trial["states"]
                        label = (
                            bool(trial["qualified"]) if "qualified" in trial else False
                        )
                        if label:
                            assert len(actions) == STEPS and not np.any(
                                trial["offsets"][-20:]
                            )
                    # Reintegrate actual excitations from standing, then let the
                    # actor continue independently. No restore on this path.
                    name = tag + "_" + arm
                    policy = RecordedPrefix(net, torch.cat((before, actions)))
                    result = assess(policy, m, raw, goal, out, name)
                    n = len(actions)
                    end = start + n
                    if result["prefix"] < end:
                        raise ValueError(f"{name} lost support in recorded prefix")
                    with np.load(out / f"{name}.npz") as run:
                        depth = run["metrics"][:, 2]
                        np.testing.assert_allclose(
                            depth[start:end], trace[:, 1], atol=1e-5, rtol=0
                        )
                        step, reason = first_violation(run["metrics"], run["loads"])
                        knee = run["joints"][:, 1::3] - np.degrees(
                            raw["stand"][walk.env.sense.knee]
                        )
                        np.testing.assert_allclose(
                            knee[start:end], trace[:, 3:5], atol=1e-5, rtol=0
                        )
                        peak = start - 1 + int(np.argmax(depth[start - 1 : end]))
                        # Use the existing independent full-cycle bilateral criterion.
                        achieved = bool(
                            np.all(
                                run["joints"][peak, 1::3] - run["joints"][0, 1::3] > 15
                            )
                        )
                        audited.append(
                            {
                                **meta,
                                "arm": arm,
                                "valid_ms": n * 10,
                                "peak_mm": depth[peak],
                                "right_peak_deg": knee[peak, 0],
                                "left_peak_deg": knee[peak, 1],
                                "bilateral_peak": int(achieved),
                                "end_mm": depth[end - 1],
                                "end_up_mm_s": trace[-1, 2] if n else None,
                                "local_qualified": int(label),
                                "complete_cycles": result["reached"],
                                "prefix_then_actor_ms": result["prefix"] * 10,
                                "first_event": reason,
                                "event_ms": step * 2 if reason else None,
                            }
                        )
    save(out / "recovery-entry.csv", starts)
    save(out / "recovery-replay.csv", audited)
    replay(
        [Attempt(out / f"42_60_40_{arm}.npz", 60) for arm in ("common", *WINDOWS)],
        out,
        ("原短搜索延续", "单段探索", "四段探索"),
        search=True,
        caption="0.62 s 分叉    /    单段在 0.70 s、四段在 1.06 s 交回网络    /    虚线为目标深度    /    首次失稳停帧",
        snapshot_step=86,
    )


@torch.no_grad()
def baseline(branch, source, out):
    """Trace the origin of left/right divergence. Diagnostic controls only."""
    from motionlab.body.physics import model
    from motionlab.experiments.studies._shared.coach import Coach
    from motionlab.experiments.studies._shared.environment import PERIOD, Batch
    from motionlab.experiments.studies._shared.network import Agent, synergy

    m = model()
    table, scores, episodes = [], [], []
    for seed in (7, 19, 42):
        raw = dict(np.load(source / str(seed) / "web.npz"))
        net = Agent(synergy(m, raw["stand"]))
        stand = np.flatnonzero((raw["reset"][:, 1] == 0) & (raw["reset"][:, 0] == 60))[
            0
        ]
        for stage, ckpt in (
            ("fixed", None),
            ("warm", branch / str(seed) / "warm.pt"),
            *(
                (f"step{j}", branch / str(seed) / "A" / f"step{j}.pt")
                for j in range(4, 32, 4)
            ),
            ("ppo", source / str(seed) / "initial.pt"),
        ):
            if ckpt is not None:
                net.load_state_dict(
                    torch.load(ckpt, map_location="cpu", weights_only=True)
                )
            env = Batch(
                m,
                raw,
                seed,
                initial_rows=np.array([stand]),
                tracking="sign",
                coach=Coach("C", 1),
            )
            cumulative = {}
            first = None
            value = total = 0.0
            for t in range(PERIOD):
                u = (
                    net(env.obs())[0].clip(0, 1).numpy()
                    if ckpt
                    else raw["activation"][None]
                )
                terms, done, _, _, fail, completed = env.step(u)
                amount = sum(float(v[0]) for v in terms.values())
                value += (0.99**t) * amount
                total += amount
                if done[0]:
                    break
                s = env.current
                right, left = s["knee"][0]
                for k, v in terms.items():
                    cumulative[k] = cumulative.get(k, 0.0) + float(v[0])
                if first is None and s["depth"][0] >= 60:
                    first = {
                        "seed": seed,
                        "stage": stage,
                        "ms": (t + 1) * 10,
                        "depth_mm": s["depth"][0],
                        "right_deg": right,
                        "left_deg": left,
                        "bilateral": int(min(right, left) > 15),
                        "down_mm_s": -s["v"][0, 2],
                        **cumulative,
                    }
                if (t + 1) % 10:
                    continue
                table.append(
                    {
                        "seed": seed,
                        "stage": stage,
                        "ms": (t + 1) * 10,
                        "right_deg": right,
                        "left_deg": left,
                        "gap_deg": left - right,
                        "depth_mm": s["depth"][0],
                        "down_mm_s": -s["v"][0, 2],
                    }
                )
            episodes.append(
                {
                    "seed": seed,
                    "stage": stage,
                    "ms": (t + 1) * 10,
                    "failed": int(fail[0]),
                    "completed": int(completed[0]),
                    "hit": int(first is not None),
                    "return": total,
                    "discounted": value,
                }
            )
            if first:
                scores.append(first)
    save(out / "recovery-baseline.csv", table)
    save(out / "recovery-credit.csv", scores)
    save(out / "recovery-episodes.csv", episodes)


def mechanics(out):
    """Resolve the whole-body COM displacement into root travel and segment motion."""
    from motionlab.body.physics import mj, model

    m = model()
    total = m.body_mass.sum()
    arms = [m.body("clavicle_" + side).id for side in "rl"]
    legs = [m.body("femur_" + side).id for side in "rl"]
    groups = np.zeros(m.nbody, dtype=int)
    for i in range(1, m.nbody):
        groups[i] = 1 if i in legs else 2 if i in arms else groups[m.body_parentid[i]]
    d = mj.MjData(m)
    rows = []
    for arm in ("single", "multi"):
        with np.load(out / f"42_60_40_{arm}.npz") as run:
            for t in range(65):
                i = 62 + t
                mj.mj_setState(
                    m,
                    d,
                    np.r_[i * 0.01, run["states"][i]],
                    mj.mjtState.mjSTATE_FULLPHYSICS,
                )
                mj.mj_forward(m, d)
                mj.mj_subtreeVel(m, d)
                root = d.xpos[1, 2]
                relative = (
                    np.bincount(groups, weights=m.body_mass * (d.xipos[:, 2] - root))
                    / total
                )
                np.testing.assert_allclose(
                    root + relative.sum(), d.subtree_com[1, 2], atol=1e-9, rtol=0
                )
                r, l = run["loads"][i - 1, :, :2].mean(axis=0)
                rows.append(
                    {
                        "arm": arm,
                        "ms": 10 * t,
                        "root_mm": 1000 * root,
                        "com_mm": 1000 * d.subtree_com[1, 2],
                        "trunk_rel_mm": 1000 * relative[0],
                        "legs_rel_mm": 1000 * relative[1],
                        "arms_rel_mm": 1000 * relative[2],
                        "up_mm_s": 1000 * d.subtree_linvel[1, 2],
                        "right_n": r,
                        "left_n": l,
                        "weight_n": -m.opt.gravity[2] * total,
                        "mass_kg": total,
                    }
                )
    save(out / "recovery-mechanics.csv", rows)
    motion(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    summary(args.path, args.out)
    check(args.source, args.path, args.out)
    mechanics(args.out)
    baseline(args.branch, args.source, args.out)
