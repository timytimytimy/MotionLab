"""Create aggregate regression and disturbance tables without sharing motion data."""

import argparse
import json
from pathlib import Path

from command_report import log, read, save


def episodes(root, out):
    rows = []
    for key in ("full", "control", "margin", "success", "curve"):
        base = root if key == "full" else root / "episode-ablate" / key
        last = base / "refined"
        if not (last / "results.json").exists():
            continue
        rows1, rows2 = log(base / "latent"), log(last)
        steps = rows1[-1]["steps"] + rows2[-1]["steps"]
        if steps != 310068:
            raise ValueError("Mismatched command PPO budget")
        for result in json.loads((last / "results.json").read_text()):
            rows.append(
                {
                    "procedure": "all" if key == "full" else "without_" + key,
                    "steps": steps,
                    "goal_mm": result["goal"],
                    "hit": int(result["hit"]),
                    "streak": result["consecutive"],
                    "valid_peak_mm": min(result["valid_peak"], result["depth"]),
                    "hold_mm": result["hold_mm"],
                    "foot_mm": result["foot"],
                    "drift_mm": result["drift"],
                    "independent_excess_deg": result["joint_excess"],
                }
            )
    save(out / "goal-episode-removal.csv", rows)


def perturb(path, seed, goal):
    cfg = json.loads((path / "verified.json").read_text())
    if cfg["seed"] != seed or goal not in cfg["goals"]:
        raise ValueError("Wrong evaluation set")
    sel = [
        r
        for r in read(path / "noise.csv")
        if int(r["goal"]) == goal and int(r["closed"]) == 1
    ]
    if [int(x["case"]) for x in sel] != list(range(1, cfg["tests"] + 1)):
        raise ValueError("Missing or duplicated paired disturbance case")
    return sel


def paired(name, seed, rows, compare):
    if len(rows) != len(compare):
        raise ValueError("Mismatched evaluation budget")
    a = [int(r["on_target"]) for r in rows]
    b = [int(r["on_target"]) for r in compare]
    return {
        "procedure": name,
        "noise_seed": seed,
        "trials": len(rows),
        "passed": sum(int(r["completion"]) for r in rows),
        "controlled": sum(int(r["controlled"]) for r in rows),
        "strict_hits": sum(a),
        "gained_vs_ppo": sum(x > y for x, y in zip(a, b, strict=True)),
        "lost_vs_ppo": sum(x < y for x, y in zip(a, b, strict=True)),
        "independent_over": sum(float(r["excess"]) > 0 for r in rows),
    }


def disturbances(root, out):
    rows = []
    for seed, folders in [
        (81379, ["verified", "margin-check", "settle-test"]),
        (111017, ["novel/refined", "novel/margin", "novel/settle"]),
    ]:
        base = perturb(root / folders[0], seed, 160)
        for name, path in zip(["ppo", "margin", "hold"], folders, strict=True):
            rows.append(paired(name, seed, perturb(root / path, seed, 160), base))
        if seed == 111017:
            for d in sorted((root / "hold-removal").glob("*")):
                test = d / "verification"
                if (test / "noise.csv").is_file():
                    if [r["probes"] for r in log(d)] != [
                        r["probes"] for r in log(root / "hold-proof")
                    ]:
                        raise ValueError("Paired training costs differ")
                    rows.append(
                        paired(
                            "without_" + d.name, seed, perturb(test, seed, 160), base
                        )
                    )
    save(out / "goal-recovery.csv", rows)


def table(folder):
    rows = sorted(read(folder / "nominal.csv"), key=lambda x: int(x["goal_mm"]))
    if len({r["goal_mm"] for r in rows}) != len(rows):
        raise ValueError("Duplicate commands in verification")
    return [
        {
            k: (v if k in ("first_violation_ms", "violation") else float(v))
            for k, v in row.items()
        }
        for row in rows
    ]


def report(root, out, matrix):
    out.mkdir(parents=True, exist_ok=True)
    episodes(root, out)
    disturbances(root, out)
    for name in matrix:
        save(out / f"goal-{name}.csv", table(root / name))
    records = []
    for folder in sorted(root.rglob("results.json")):
        d = folder.parent
        if not (d / "config.json").exists() or not (d / "log.jsonl").exists():
            continue
        cfg = json.loads((d / "config.json").read_text())
        if "nsy" not in cfg or "mode" not in cfg:
            continue
        run = log(d)
        for r in run:
            records.append(
                {
                    "procedure": str(d.relative_to(root)),
                    "start": cfg["start"],
                    "goal": cfg["goal"],
                    "mode": cfg["mode"],
                    "iteration": r["iteration"],
                    "steps": r["steps"],
                    "seconds": r["seconds"],
                    "depth_mm": r["depth"],
                    "held": int(r["stood"]),
                    "drift_mm": r["drift"],
                    "slip_mm": r["slip"],
                    "knee_deg": r["error"],
                    "height_error_mm": r["tail"],
                    "sampled_margin_deg": r["margin"],
                    "probes": r.get("probes", ""),
                    "second_order": int(r.get("corrected", False)),
                }
            )
    save(out / "goal-curriculum.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--matrix", nargs="+", default=["check200"])
    report(**vars(p.parse_args()))
