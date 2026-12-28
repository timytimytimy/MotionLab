"""Tracking utilities shared by archived studies."""

import csv
import json

import numpy as np
import torch

from motionlab.body.physics import mj, model
from motionlab.data.web import TRACK_JOINTS, TRACK_NAMES, VALID_DEPTHS, track_ids
from motionlab.evaluation import first_violation
from motionlab.evaluation.validation import score
from motionlab.experiments.studies._shared.environment import Batch
from motionlab.experiments.studies._shared.network import Agent, synergy
from motionlab.experiments.studies._shared.optim import assess
from motionlab.experiments.studies._shared.reward import direction_hits


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def metrics(run, goal):
    h = run["metrics"]
    step, cause = first_violation(h, run["loads"])
    prefix = min(len(h), (int(step) - 1) // 5)
    z = h[:prefix, 2]
    speed = 100 * np.diff(np.r_[0, z])
    p = int(z.argmax()) if len(z) else 0
    cycles = score(run, goal)
    return {
        "prefix_s": prefix / 100,
        "event": cause,
        "drop_mm": z.max(initial=0),
        "speed_at_peak_mm_s": speed[p] if len(z) else None,
        "max_rise_after_peak_mm": z[p] - z[p:].min() if len(z) else 0,
        "max_independent_excess_prefix_deg": run["excess_deg"][:prefix].max(initial=0),
        "peak_at_end": bool(len(z) and p == len(z) - 1),
        "complete": sum(r["passed"] for r in cycles),
        "stable_return": sum(r["passed"] for r in score(run, 0.001)),
        "three_pass": bool(
            len(cycles) == 3
            and all(r["passed"] and r["depth_mm"] <= goal + 5 for r in cycles)
        ),
    }


GOALS = (60, 80, 160, 180)


DURATION = 210


def movement_metrics(angles, ref, n):
    """Evaluate equal wall time; angle magnitude is never a gate in sign training."""
    if n < 50:
        return dict.fromkeys(
            [
                "hit10",
                "hit50",
                "useful50",
                "delta_error50_deg",
                "hip_hit50",
                "knee_hit50",
                "hip_travel_deg",
            ]
        )
    q, r = angles[:51], ref[:51]
    a, b = np.diff(q, axis=0), np.diff(r, axis=0)
    hits, active = direction_hits(a, b)
    # Disjoint 50 ms windows expose changes that cancel out over several commands.
    da, db = np.diff(q[::5], axis=0), np.diff(r[::5], axis=0)
    ok, moving = direction_hits(da, db)
    return {
        "hit10": hits.sum() / max(1, active.sum()),
        "hit50": ok.sum() / max(1, moving.sum()),
        "useful50": (ok & (abs(da) >= 0.25 * abs(db))).sum() / max(1, moving.sum()),
        "delta_error50_deg": np.rad2deg(abs(da - db)).mean(),
        "hip_hit50": ok[:, :2].sum() / max(1, moving[:, :2].sum()),
        "knee_hit50": ok[:, 2:4].sum() / max(1, moving[:, 2:4].sum()),
        "hip_travel_deg": np.rad2deg(q[-1, :2] - q[0, :2]).mean(),
    }


def reference(web, goal):
    split = "valid" if goal in VALID_DEPTHS else "train"
    clips = web[split + "_clips"]
    (index,) = np.flatnonzero((clips[:, 0] == goal) & (clips[:, 1] == DURATION))
    return web[split + "_angles"][index, : clips[index, 2]]


def differences(angles, ref, n):
    # Position zero is the reset, not the outcome of the first command.
    deg = np.abs(np.rad2deg(angles[1 : n + 1] - ref[1 : n + 1]))
    if not n:
        return dict.fromkeys(["mean_deg", "first_500ms_deg", *TRACK_JOINTS])
    return {
        "mean_deg": deg.mean(),
        "first_500ms_deg": deg[:50].mean() if n >= 50 else None,
        **dict(zip(TRACK_JOINTS, deg.reshape(n, -1, 2).mean(axis=(0, 2)), strict=True)),
    }


def read_info(root, arm):
    info = json.loads((root / arm / "summary.json").read_text())
    if info["mujoco"] != mj.__version__:
        raise ValueError(f"MuJoCo mismatch at {root / arm}")
    return info


def mean(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return float(np.mean(values)) if values else None


def turn_rows(roots, arms):
    """By actual reset phase, never assign a new curriculum slot retroactively."""
    for root in roots:
        for arm in arms:
            lines = (root / arm / "train.jsonl").read_text().splitlines()
            points = [json.loads(line) for line in lines]
            log = points[-1]
            if "turn_audit" not in log:
                continue
            info = read_info(root, arm)
            if log["step"] != info["steps"]:
                raise ValueError("Missing final training record")
            for i, phase in enumerate(("stand", "descent", "near", "bottom", "ascent")):
                counts = {k: v[i] for k, v in log["turn_audit"].items()}
                pending = counts["turns"] - counts["early_end"] - counts["observed_200"]
                if pending < 0 or counts["continued_200"] > counts["observed_200"]:
                    raise ValueError("Inconsistent follow-up")
                yield dict(
                    arm=arm,
                    seed=info["seed"],
                    start=phase,
                    starts=log["starts"][i],
                    **counts,
                    pending=pending,
                )


def standing(out, m, raw, nets, seed):
    ids = track_ids(m)
    init = {k: raw[k] for k in ("stand", "activation")}
    for goal in GOALS:
        trial = {}
        for arm, net in nets.items():
            tag = f"{seed}_{arm}_{goal}"
            assess(net, m, init, goal, out, tag)
            with np.load(out / (tag + ".npz")) as saved:
                run = dict(saved)
            trial[arm] = metrics(run, goal), run["states"][:, ids]
        ref = reference(raw, goal)
        n = min(
            len(ref) - 1,
            *(round(stats["prefix_s"] * 100) for stats, _ in trial.values()),
        )
        for arm, (stats, q) in trial.items():
            yield {
                "arm": arm,
                "seed": seed,
                "goal_mm": goal,
                "held_out": goal in VALID_DEPTHS,
                "matched_frames": n,
                **stats,
                **differences(q, ref, n),
                **movement_metrics(q, ref, n),
            }


def bottoms(m, raw, nets, seed):
    """As in compare_tracking.bottom_check, with separate knee/whole-leg tests."""
    ids = track_ids(m)[:4]
    rows = np.flatnonzero(raw["reset"][:, 1] == 3)
    if len(rows) != 15:
        raise ValueError("Expected 15 bottom poses")
    for arm, net in nets.items():
        env = Batch(m, raw, seed, initial_rows=rows)
        q0 = env.current["q"][:, ids].copy()
        d0 = env.current["depth"].copy()
        live = np.ones(len(rows), dtype=bool)
        for k in range(1, 21):
            _, done, *_ = env.step(net(env.obs())[0].clip(0, 1).numpy())
            live &= ~done
            if k not in (10, 20):
                continue
            ext = np.rad2deg(q0 - env.current["q"][:, ids])
            rise = d0 - env.current["depth"]
            for i, row in enumerate(rows):
                clip = raw["reset_ref"][row, 0]
                goal, duration, _ = raw["train_clips"][clip]
                up = live[i] and rise[i] > 0 and (ext[i, 2:] > 0).all()
                yield {
                    "arm": arm,
                    "seed": seed,
                    "goal_mm": goal,
                    "duration": duration,
                    "ms": 10 * k,
                    "valid": bool(live[i]),
                    "rise_mm": float(rise[i]) if live[i] else None,
                    "knee_extension_deg": float(ext[i, 2:].mean()) if live[i] else None,
                    "hip_extension_deg": float(ext[i, :2].mean()) if live[i] else None,
                    "knees_up": bool(up),
                    "hips_knees_up": bool(up and (ext[i, :2] > 0).all()),
                }


def summarize(standing_rows, bottom_rows, arms):
    for arm in arms:
        trials = [r for r in standing_rows if r["arm"] == arm]
        row = {"arm": arm}
        for prefix, subset in [
            ("", trials),
            ("held_", [r for r in trials if r["held_out"]]),
        ]:
            row.update(
                {
                    prefix + "n": len(subset),
                    prefix + "complete": sum(r["complete"] > 0 for r in subset),
                    prefix + "stable_return": sum(
                        r["stable_return"] > 0 for r in subset
                    ),
                    prefix + "three_pass": sum(r["three_pass"] for r in subset),
                    prefix + "matched_500ms": sum(
                        r["matched_frames"] >= 50 for r in subset
                    ),
                }
            )
            for key in (
                "prefix_s",
                "hit10",
                "hit50",
                "useful50",
                "hip_hit50",
                "knee_hit50",
                "first_500ms_deg",
                "mean_deg",
                "hip_travel_deg",
                "max_rise_after_peak_mm",
            ):
                row[prefix + key] = mean(subset, key)
        for ms in (100, 200):
            subset = [r for r in bottom_rows if r["arm"] == arm and r["ms"] == ms]
            prefix = f"bottom_{ms}_"
            row[prefix + "n"] = len(subset)
            for key in ("valid", "knees_up", "hips_knees_up"):
                row[prefix + key] = sum(r[key] for r in subset)
            for key in ("rise_mm", "knee_extension_deg", "hip_extension_deg"):
                row[prefix + key] = mean(subset, key)
        yield row


@torch.no_grad()
def compare(out, roots, arms):
    if len(set(arms)) != len(arms):
        raise ValueError("Duplicate arm")
    out.mkdir(parents=True, exist_ok=True)
    info = [[read_info(path, arm) for arm in arms] for path in roots]
    budgets = {(i["steps"], i["updates"]) for run in info for i in run}
    if (
        len(budgets) != 1
        or any(len({i["seed"] for i in run}) != 1 for run in info)
        or len({run[0]["seed"] for run in info}) != len(roots)
    ):
        raise ValueError("Unpaired budget, mismatched or duplicate seed")
    m = model()
    trials, locals_, curves = [], [], []
    for root, run in zip(roots, info, strict=True):
        seed = run[0]["seed"]
        raw = dict(np.load(root / "web.npz"))
        if tuple(raw["track_names"]) != TRACK_NAMES:
            raise ValueError("Web joint order mismatch")
        nets = {}
        q = synergy(m, raw["stand"])
        for arm, data in zip(arms, run, strict=True):
            net = Agent(q.clone())
            net.load_state_dict(
                torch.load(
                    root / arm / "final.pt", map_location="cpu", weights_only=True
                )
            )
            nets[arm] = net.eval()
            for point in data.get("evals", []):
                if point["goal"] == 160:
                    curves.append(
                        {
                            "seed": seed,
                            "arm": arm,
                            "step": point["step"],
                            "prefix_s": point["prefix"] / 100,
                            "complete": point["reached"],
                        }
                    )
        trials.extend(standing(out, m, raw, nets, seed))
        locals_.extend(bottoms(m, raw, nets, seed))
    summary = list(summarize(trials, locals_, arms))
    for name, rows in [
        ("standing", trials),
        ("bottom", locals_),
        ("summary", summary),
        ("curves", curves),
        ("turns", list(turn_rows(roots, arms))),
    ]:
        if rows:
            save(out / (name + ".csv"), rows)
    return summary, curves, len(roots), next(iter(budgets))[0]
