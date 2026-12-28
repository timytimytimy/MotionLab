"""Report only independent unbroken reps. Keep training prefixes in a separate table."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from motionlab.evaluation import first_violation
from motionlab.evaluation.validation import score
from motionlab.experiments.studies._shared.command import strict
from motionlab.experiments.studies._shared.conditional import code
from motionlab.experiments.studies._shared.course import log, save, table
from motionlab.experiments.studies._shared.environment import PERIOD
from motionlab.experiments.studies._shared.skill_model import SkillPolicy


def read_json(path):
    return json.loads(path.read_text())


def cycles(path, goal):
    with np.load(path, allow_pickle=False) as data:
        a = dict(data)
    if int(a["period"]) != PERIOD:
        raise ValueError("Period mismatch")
    rows = []
    for report in score(a, goal):
        k = report["rep"] - 1
        sl = slice(k * PERIOD, (k + 1) * PERIOD)
        h = a["metrics"][sl]
        f = a["loads"][sl]
        step, reason = first_violation(h, f)
        ticks = (step - 1) // 5
        ok = strict(report, goal)
        rows.append(
            {
                "goal_mm": goal,
                "rep": k + 1,
                "strict": int(ok),
                "complete_ticks": report["frames"],
                "support_and_drift_valid_ticks": ticks,
                "valid_prefix_peak_mm": h[:ticks, 2].max(initial=0),
                "successful_peak_mm": report["depth_mm"] if ok else "",
                "drift_mm": report["horizontal_mm"],
                "foot_mm": report["foot_mm"],
                "min_foot_N": report["min_foot_N"],
                "max_other_N": float(f[:, :, 2].max()),
                "hold_mm": abs(h[-50:, 2]).max() if len(h) == PERIOD else "",
                "return_speed_mm_s": report["return_speed_mm_s"],
                "knee_error_deg": report["end_knee_error_deg"],
                "independent_over_deg": report["independent_excess_deg"],
                "coupled_over_deg": report["coupled_excess_deg"],
                "coupled_over_mm": report["coupled_excess_mm"],
                "first_contact_or_drift_failure": reason,
            }
        )
        if not ok:
            break
    return rows


def policy_report(root, out, name, top=200):
    d = root / name
    digest = hashlib.sha256((d / "policy.pt").read_bytes()).hexdigest()
    rows = []
    verification = []
    for part in ("check", "other"):
        folder = d / part
        if not (folder / "nominal.csv").exists():
            continue
        cfg = read_json(folder / "verified.json")
        if digest != cfg["sha256"]:
            raise ValueError("All commands must use one policy")
        for entry in table(folder):
            entry["requested_cycles"] = cfg["reps"]
            goal = int(entry["goal_mm"])
            if goal not in cfg["goals"] or entry["goal_mm"] != goal:
                raise ValueError("Command set does not match")
            if cfg["reps"] >= 3:
                samples = cycles(folder / f"{goal}.npz", goal)
                if sum(s["strict"] for s in samples) != entry["consecutive"]:
                    raise ValueError("The uninterrupted sequence count changed")
                verification.extend(samples)
            rows.append(entry)
    rows.sort(key=lambda x: x["goal_mm"])
    if [r["goal_mm"] for r in rows] != list(range(120, top + 1)):
        raise ValueError("Missing or duplicate command in independent grid")
    save(out / f"{name}-cycles.csv", verification)
    save(out / f"{name}-grid.csv", rows)
    print(
        name,
        digest,
        "strict",
        int(sum(r["accurate"] for r in rows)),
        len(rows),
        flush=True,
    )


@torch.no_grad()
def actuator_report(root, out, name):
    """Inspect what the actuator clamp removed. Use factual loads, never a target."""
    torch.set_num_threads(1)
    paths = [(root / name, "check", g) for g in (120, 140, 160, 180, 200)]
    for extra in ("growth220", "increase/delivered"):
        if (root / extra / "results.json").is_file():
            paths.append((root / extra, "", 220))
    rows = []
    for folder, sub, g in paths:
        actor = SkillPolicy.load(folder / "policy.pt").eval()
        with np.load(folder / sub / f"{g}.npz", allow_pickle=False) as data:
            # Use the same interval for every command, including missed goals.
            t = np.arange(64, 120, 5)
            if len(data["u"]) <= t[-1]:
                continue
            ob = np.c_[data["states"][t], data["loads"][t - 1, :, :2].mean(1)]
            raw = np.vstack(
                [actor.act(torch.from_numpy(o).float(), code(g)).numpy() for o in ob]
            )
            sent = raw.clip(0.0, 1.0)
            np.testing.assert_allclose(sent, data["u"][t], atol=2e-6, rtol=0)
            depth = data["metrics"][t - 1, 2]
        for region, ids in (("leg", slice(274, 354)), ("upper", slice(0, 274))):
            u = raw[:, ids]
            rows.append(
                {
                    "procedure": str(folder.relative_to(root)),
                    "goal_mm": g,
                    "region": region,
                    "samples": u.size,
                    "peak_sampled_mm": depth.max(),
                    "raw_min": u.min(),
                    "raw_max": u.max(),
                    "fraction_below_zero": (u < 0).mean(),
                    "fraction_above_one": (u > 1).mean(),
                    "fraction_clipped": ((u < 0) | (u > 1)).mean(),
                    "mean_clipped_amount": abs(u - sent[:, ids]).mean(),
                }
            )
    save(out / f"{name}-excitation.csv", rows)


def paired_trials(cfg, records):
    """A cost signature also counting every physically simulated prefix."""
    horizons = [int(r["horizon"]) for r in records]
    if cfg["schedule"] != horizons:
        raise ValueError("Schedule mismatch")
    per_step = 16 * cfg["units"] + 18
    if any(r["trials"] != per_step for r in records):
        raise ValueError("Missing policy probe or repair")
    if cfg.get("advance_from"):
        prefix = PERIOD * 2
    else:
        branches = 3 if cfg.get("span") else 1
        other = sum(
            1 + cfg.get("protect", []).count(a)
            for a in (120, 140, 160, 180, 200)
            if a != cfg["goal"]
        )
        prefix = (cfg["periods"] * PERIOD + 115) * branches + PERIOD * other
    expected = prefix + np.cumsum(horizons) * per_step
    if not np.array_equal(expected, [r["steps"] for r in records]):
        raise ValueError("Incomplete physics budget")
    return (
        cfg["initial_sha256"],
        cfg.get("web_sha256"),
        cfg.get("mujoco"),
        cfg["seed"],
        cfg["goal"],
        cfg.get("advance_from"),
        cfg["periods"],
        cfg["units"],
        cfg["probe"],
        cfg.get("band"),
        cfg.get("span"),
        tuple(sorted(horizons)),
        prefix,
    )


def arm_group(tag, cfg):
    if tag.startswith(("repeat-ablation/", "recovery/no-pos-")):
        return f"repeat{cfg['goal']}"
    if tag in ("recur160", "recur180", "recur200"):
        return f"repeat{cfg['goal']}"
    if tag.startswith("neighborhood/"):
        return tag.rsplit("-", 1)[0]
    if cfg.get("advance_from"):
        return f"{cfg['advance_from']}to{cfg['goal']}-{cfg['units']}x{len(cfg['schedule'])}"
    return None


def progress(root, out):
    rows = []
    completed = []
    signatures = {}
    paths = [
        root / name
        for name in (
            "recur140",
            "triple140",
            "recur160",
            "triple160",
            "recur180",
            "triple180",
            "recur200",
            "triple200",
            "growth220",
        )
    ]
    for sub in (
        "repeat-ablation",
        "coord",
        "increase",
        "recovery",
        "neighborhood",
        "midpoint",
    ):
        paths.extend(sorted((root / sub).glob("*")))
    for path in paths:
        if not (path / "results.json").exists():
            continue
        cfg = read_json(path / "config.json")
        if "schedule" not in cfg or not cfg["schedule"]:
            continue
        records = log(path)
        tag = str(path.relative_to(root))
        key = arm_group(tag, cfg)
        if key and not all(cfg.get(k) for k in ("web_sha256", "mujoco")):
            raise ValueError(f"Missing environment identity for paired trial {tag}")
        signature = paired_trials(cfg, records)
        if key and signatures.setdefault(key, signature) != signature:
            raise ValueError(f"Incompatible paired trials in {key} for {tag}")
        goal = cfg["goal"]
        for item in records:
            rows.append(
                {
                    "procedure": tag,
                    "goal_mm": goal,
                    "rep": 1 if cfg.get("advance_from") else cfg["periods"] + 1,
                    "iteration": item["iteration"],
                    "training_goal_mm": item.get("training_goal", goal),
                    "control_steps": item["steps"],
                    "horizon_ms": item["horizon"] * 10,
                    "valid_prefix_ms": item["valid"] * 10,
                    "peak_mm": item["depth"],
                    "max_depth_deviation_mm": item["zerr"],
                    "cost_before": item["before"],
                    "cost_after": item["cost"],
                    "seconds": item["seconds"],
                }
            )
        check = cycles(path / f"{goal}.npz", goal)
        count = sum(r["strict"] for r in check)
        if read_json(path / "results.json")["consecutive"] != count:
            raise ValueError("Rep count mismatch")
        steps = records[-1]["steps"]
        if path.parent.name == "repeat-ablation":
            source = hashlib.sha256(
                (root / "group-fixed/policy.pt").read_bytes()
            ).hexdigest()
            if cfg["initial_sha256"] != source or cfg["seed"] != 7 or steps != 197714:
                raise ValueError("Unpaired successor ablation")
        last = check[
            min(len(check) - 1, cfg["periods"]) if not cfg.get("advance_from") else 0
        ]
        completed.append(
            {
                "procedure": tag,
                "goal_mm": goal,
                "steps": steps,
                "seconds": records[-1]["seconds"],
                "consecutive": count,
                "rep": last["rep"],
                "valid_peak_mm": last["valid_prefix_peak_mm"],
                "strict": last["strict"],
                "knee_error_deg": last["knee_error_deg"],
                "joint_over_deg": last["independent_over_deg"],
                "valid_ms": last["support_and_drift_valid_ticks"] * 10,
            }
        )
    save(out / "successor-training.csv", rows)
    save(out / "successor-results.csv", completed)


def neighbourhood(root, out):
    """Compare neighbouring commands using the same window and the same parent."""
    data = []
    folders = sorted((root / "neighborhood").glob("*/check/nominal.csv"))
    for csv in folders:
        folder = csv.parent.parent
        cfg = read_json(folder / "config.json")
        g, s = cfg["goal"], cfg["span"]
        verify = read_json(csv.parent / "verified.json")
        if (
            verify["reps"] != 3
            or verify["sha256"]
            != hashlib.sha256((folder / "policy.pt").read_bytes()).hexdigest()
        ):
            raise ValueError("Verify all participating policies for three full cycles")
        parent = root / "knots200"
        if (
            cfg["initial_sha256"]
            != hashlib.sha256((parent / "policy.pt").read_bytes()).hexdigest()
        ):
            raise ValueError(
                "Choose the correct common parent for the neighbourhood comparison"
            )
        earlier = {r["goal_mm"]: r["consecutive"] for r in table(parent / "other")}
        rows = table(csv.parent)
        if [r["goal_mm"] - g for r in rows] != [-8, -5, -3, -1, 0, 1, 3, 5, 8]:
            raise ValueError("Compare the same nine test commands")
        for row in rows:
            sample = int(row["goal_mm"])
            data.append(
                {
                    "trial": folder.name,
                    "steps": log(folder)[-1]["steps"],
                    "pool": int(cfg["pool"]),
                    "vary": int(cfg["vary"]),
                    "goal_mm": sample,
                    "training_branch": int(abs(sample - g) in (0, s)),
                    "used_for_updates": int(
                        sample == g or (cfg["vary"] and abs(sample - g) == s)
                    ),
                    "count_before": int(earlier[sample]),
                    "count_after": int(row["consecutive"]),
                }
            )
    if data:
        save(out / "neighborhood.csv", data)


def report(root, out, name=None, top=200):
    out.mkdir(exist_ok=True, parents=True)
    progress(root, out)
    neighbourhood(root, out)
    if name:
        policy_report(root, out, name, top)
        if (root / name / "check/200.npz").exists():
            actuator_report(root, out, name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--name")
    p.add_argument("--top", type=int, default=200)
    report(**vars(p.parse_args()))
