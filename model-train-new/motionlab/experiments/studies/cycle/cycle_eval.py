"""Matched checks of all eight combinations, plus the previous incumbent."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from motionlab.body.physics import model
from motionlab.experiments.studies._shared.ablation_plot import render
from motionlab.experiments.studies._shared.arm_review import (
    assess_one,
    audit,
    check_run,
    summarize,
)
from motionlab.experiments.studies._shared.cycle_plan import (
    ARMS,
    CANDIDATES,
    FACTORS,
    FULL,
    LABELS,
)
from motionlab.experiments.studies._shared.mix_plan import SEEDS
from motionlab.experiments.studies._shared.replay import Attempt, replay
from motionlab.experiments.studies._shared.tracking import save
from motionlab.experiments.studies._shared.turns import paired

GROUPS = {"base": "原 C 基线", FULL: LABELS[FULL], **LABELS}


def edges():
    """Each pair differs by exactly one switch, with the enabled arm second."""
    for a, old in ARMS.items():
        for b, new in ARMS.items():
            diff = [k for k in FACTORS if old[k] != new[k]]
            if len(diff) == 1 and new[diff[0]]:
                yield a, b


def verify(folder, seed, arm):
    baseline = arm == "base"
    cfg = CANDIDATES["parent" if baseline else arm]
    name = "base" if baseline else "pulse"
    records = check_run(folder, seed, name)
    meta = json.loads((folder / "summary.json").read_text())
    if not baseline:
        if (
            meta["cycle"] != arm
            or meta["factors"] != cfg
            or any(
                r["factors"] != cfg or ("archive" in r) != cfg["archive"]
                for r in records
            )
        ):
            raise ValueError(f"Configuration mismatch {folder}")
        if not sum(r["pulse_steps"] for r in records):
            raise ValueError("No pulses recorded")
    row = audit(seed, name, records)
    row.update(
        arm=arm,
        min_future=cfg.get("min_future", 0),
        **{k: cfg[k] for k in FACTORS},
        threads=meta.get("threads", 0),
        total_s=meta["seconds"],
        ends=sum(r["ends"] for r in records),
        failures=sum(r["failures"] for r in records),
    )
    for field in ("update_s", "sample_s"):
        row[field] = None if baseline else sum(r[field] for r in records)
    for key in ("tracking", "coordination", "turn", "recovery"):
        row[key + "_total"] = 1280 * sum(r["terms"][key] for r in records)
    categories = records[-1].get("archive", {})
    bins = []
    for k in ("saved", "restored", "misses", "steps", "turns"):
        values = categories.get(k, [0] * 5)
        if values[0] or len(values) != 5:
            raise ValueError("A branch was counted as a standing start")
        row["branch_" + k] = sum(values)
    if cfg["archive"]:
        if not 0 < row["branch_steps"] <= row["steps"] * 8 // 20:
            raise ValueError("Archive missing or exceeding assigned lanes")
        if row["branch_turns"] > row["turns_other"]:
            raise ValueError("Unmatched branch turns")
        for band in range(1, 5):
            bins.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "band": band,
                    **{k: v[band] for k, v in categories.items()},
                }
            )
    return row, bins


def evaluate(source, incumbent, out, wait_seconds, screened=False):
    groups = {FULL: "三项组合", "screened": "延迟入库"} if screened else GROUPS
    prefix = "screened" if screened else "cycle"
    out.mkdir(parents=True, exist_ok=True)
    m = model()
    knees = [m.joint(f"knee_angle_{s}").qposadr[0] for s in "rl"]
    for seed in SEEDS:
        for file in ("web.npz", "warm.pt"):
            if (source / str(seed) / file).read_bytes() != (
                incumbent / str(seed) / file
            ).read_bytes():
                raise ValueError("Unmatched initialization")
    audit_rows, archive, curves, tests, probe = [], [], [], [], []
    until = time.monotonic() + wait_seconds
    pending = {
        (arm, s): (incumbent / str(s) / "C" if arm == "base" else source / str(s) / arm)
        for arm in groups
        for s in SEEDS
    }
    while pending:
        ready = [k for k, v in pending.items() if (v / "summary.json").is_file()]
        if not ready:
            if time.monotonic() >= until:
                raise FileNotFoundError(str(pending))
            time.sleep(3)
        for arm, seed in ready:
            folder = pending.pop((arm, seed))
            row, bins = verify(folder, seed, arm)
            audit_rows.append(row)
            archive.extend(bins)
            raw = dict(np.load(folder.parent / "web.npz"))
            curve, test, switch = assess_one(
                m,
                raw,
                np.degrees(raw["stand"][knees]),
                folder,
                seed,
                arm,
                out,
                cycle=arm != "base",
                extended=True,
            )
            curves.extend(curve)
            tests.extend(test)
            probe.extend(switch)
            print("Checked", seed, arm, flush=True)
    for table in (audit_rows, archive, curves, tests, probe):
        table.sort(key=lambda r: (tuple(groups).index(r["arm"]), r["seed"]))
    total = list(summarize(tests, groups))
    for row in total:
        row["continued_200"] = sum(
            r["continued_200"] for r in tests if r["arm"] == row["arm"]
        )
    comparisons = (
        [(FULL, "screened")]
        if screened
        else [("base", FULL), ("parent", FULL), *edges()]
    )
    for name, rows in (
        ("curves", curves),
        ("standing", tests),
        ("switch", probe),
        ("summary", total),
        ("pairs", list(paired(tests, comparisons))),
        ("audit", audit_rows),
        ("archive", archive),
    ):
        if rows:
            save(out / f"{prefix}-{name}.csv", rows)
    if screened:
        return
    render(
        out,
        curves,
        tests,
        GROUPS,
        heading="徒手深蹲    /    观测、进度与起点消融",
        compare_name="三项组合",
    )
    arms = ("parent", "ground", "ground_progress", FULL)
    replay(
        [Attempt(out / f"19_{a}_60.npz", 60) for a in arms],
        out,
        ("原脉冲组", "加分脚合力", "再加进度对齐", "再加真实分叉"),
        search=True,
        policy_comparison=True,
        caption="种子 19    /    从站立出发，关闭探索    /    相同目标 60 mm    /    首次违规即停帧，末帧保持仅供阅读",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "incumbent", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--screened", action="store_true")
    p.add_argument("--wait-seconds", type=int, default=0)
    torch.set_num_threads(1)
    evaluate(**vars(p.parse_args()))
