"""Rebuild the paired, noise-free study 77 tables directly from the native rows."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, median

PARENTS = {
    "oldmix": "legacy70",
    "legacyppo": "oldmix",
    "scale": "state70",
    "more1": "state70",
    "mix1": "state70",
    "balance": "state70",
    "combined": "scale",
    "ppo-more": "more1",
    "ppo-mix": "mix1",
    "ppo-balance": "balance",
    "ppo-combined": "combined",
}
SIZES = dict(known=8, width=16, angle=8, body=16)
SIZES.update(
    {"width-angle": 16, "body-width": 32, "body-angle": 16, "body-width-angle": 32}
)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def checked(rows, count):
    """The axis varies at constant nominal case ID. Pair on the reset as well."""
    table = {(r["case"], r["reset"]): r for r in rows}
    if len(table) != len(rows) or len(table) != count:
        raise ValueError("Duplicate or missing native assessments")
    return table


def successes(table):
    return {k for k, row in table.items() if int(row["atg_contact"])}


def stats(table, before=None):
    passed = successes(table)
    ref = successes(before) if before is not None else set()
    rows = list(table.values())
    errors = Counter(r["first_failure"] for r in rows if r["first_failure"])
    return dict(
        n=len(rows),
        success=len(passed),
        reached=sum(int(r["reached"]) for r in rows),
        retained=len(ref & passed) if before is not None else "",
        gained=len(passed - ref) if before is not None else "",
        lost=len(ref - passed) if before is not None else "",
        median_mm=round(median(float(r["physical_prefix_peak_mm"]) for r in rows), 3),
        mean_valid_s=round(0.01 * mean(int(r["uninterrupted_ticks"]) for r in rows), 5),
        joint_first=errors["独立关节越界"],
        foot_first=errors["足部位移超标"],
        horizontal_first=errors["重心水平位移超标"],
    )


def export(root, out):
    def info(folder, key="summary"):
        return json.loads((root / folder / (key + ".json")).read_text())

    def write(key, rows):
        with (out / ("study77-" + key + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    frozen = info("final", "protocol")["policies"]
    records = read(root / "final" / "evaluation.csv")
    expected = info("final")["assessments"]
    if (
        len(frozen) != 21
        or set(frozen) != {r["policy"] for r in records}
        or set(expected) != set(frozen)
    ):
        raise ValueError("Invalid frozen roster")
    domains = {
        "saved": {},
        "dev": {},
        "all": {},
        "changed": {},
        "new_body": {},
        **{k: {} for k in SIZES},
    }
    for name, entry in frozen.items():
        folder = {
            "F6": "control",
            "legacy70": "control",
            "legacyppo": "legacy-eval",
        }.get(name, name)
        if folder in ("control", "legacy-eval"):
            h = info(folder, "protocol")["policies"][name]["policy"]
        else:
            h = info(folder)["policy"]
        if h != entry["policy"]:
            raise ValueError("Policy mismatch")
        base = read(root / folder / "evaluation.csv")
        if folder == "control":
            base = [r for r in base if r["policy"] == name]
        for split, n in [("saved", 70), ("dev", 36)]:
            domains[split][name] = checked([r for r in base if r["split"] == split], n)
        subset = [r for r in records if r["policy"] == name]
        if Counter(r["split"] for r in subset) != SIZES:
            raise ValueError("Invalid cohort counts")
        domains["all"][name] = checked(subset, 144)
        if (
            len(successes(domains["all"][name]))
            != expected[name]["holdout"]["total"]["success"]
        ):
            raise ValueError("Summary changed")
        domains["changed"][name] = checked(
            [r for r in subset if r["split"] != "known"], 136
        )
        domains["new_body"][name] = checked(
            [r for r in subset if r["split"].startswith("body")], 96
        )
        for key, n in SIZES.items():
            domains[key][name] = checked([r for r in subset if r["split"] == key], n)
    tables = []
    for label, panel in domains.items():
        for name, table in panel.items():
            if table.keys() != panel["F6"].keys():
                raise ValueError("Reset changed across policies")
            parent = PARENTS.get(name, "")
            tables.append(
                dict(
                    split=label,
                    policy=name,
                    parent=parent,
                    **stats(table, panel.get(parent)),
                )
            )
    write("native", tables)
    pairs = []
    for split in ("saved", "dev", "changed", "new_body"):
        for src, dst in [
            ("single70", "hist70"),
            ("hist70", "state70"),
            ("hist-7102", "state-7102"),
            ("hist-7103", "state-7103"),
            ("more1", "mix1"),
            ("more1", "balance"),
            *((k, v) for v, k in PARENTS.items()),
        ]:
            x, y = domains[split][src], domains[split][dst]
            delta = [
                float(y[k]["physical_prefix_peak_mm"])
                - float(x[k]["physical_prefix_peak_mm"])
                for k in x
            ]
            pairs.append(
                dict(
                    split=split,
                    original=src,
                    candidate=dst,
                    n=len(x),
                    deeper=sum(v > 0 for v in delta),
                    median_delta_mm=round(median(delta), 3),
                    mean_delta_mm=round(mean(delta), 3),
                    gained=len(successes(y) - successes(x)),
                    lost=len(successes(x) - successes(y)),
                )
            )
    write("pairs", pairs)
    ppo = []
    old = info("legacy-B7101", "config")
    for name in ("legacyppo", "ppo-more", "ppo-mix", "ppo-balance", "ppo-combined"):
        folder = "legacy-B7101" if name == "legacyppo" else name
        s = info(folder)
        c = info(folder, "config")
        if (
            c["initial"] != old["initial"]
            or c.get("bodies", c.get("names")) != old["names"]
            or any(
                c[key] != old[key]
                for key in (
                    "goal",
                    "replicas",
                    "period",
                    "seed",
                    "sigma",
                    "epochs",
                    "kl",
                    "horizon",
                    "rate",
                )
            )
        ):
            raise ValueError("PPO conditions changed")
        if (
            c.get("base", c["policy"]) != frozen[PARENTS[name]]["policy"]
            or s["policy"] != frozen[name]["policy"]
        ):
            raise ValueError("Wrong branch or final weight")
        if s["steps"] != 16 or s["attempts"] != 4608:
            raise ValueError("Incorrect sampling budget")
        curve = [
            json.loads(line)
            for line in (root / folder / "curve.jsonl").read_text().splitlines()
        ]
        if [r["round"] for r in curve] != list(range(1, 17)):
            raise ValueError("Missing update")
        ppo.append(
            dict(
                policy=name,
                search_steps=info(PARENTS[name])["search_steps"],
                **{
                    k: s[k]
                    for k in (
                        "attempts",
                        "hits",
                        "depth",
                        "returned",
                        "live_steps",
                        "computed_steps",
                        "epochs_accepted",
                    )
                },
                sample_s=round(s["sample_s"], 3),
                update_s=round(s["update_s"], 3),
                torch_peak_MiB=round(max(r["peak_bytes"] for r in curve) / 2**20, 2),
                mean_command_rms=mean(r["command_rms"] for r in curve),
            )
        )
    write("ppo", ppo)
    metrics = []
    for name in ["gru18", *sorted(frozen.keys() - {"F6", "legacy70"})]:
        folder = "legacy-B7101" if name == "legacyppo" else name
        for line in (root / folder / "curve.jsonl").read_text().splitlines():
            row = json.loads(line)
            stage = (
                "ppo"
                if "round" in row
                else (
                    "correction" if "original_rms" in row and name != "more1" else "bc"
                )
            )
            metrics.append(
                dict(
                    policy=name,
                    stage=stage,
                    step=row.get("round", row.get("step")),
                    demo_rms=row.get("rms", "")
                    if stage == "bc" and name != "more1"
                    else row.get("original_rms", ""),
                    recovery_rms=row.get("extra_rms", "")
                    if stage == "correction"
                    else "",
                    **{
                        k: row.get(k, "")
                        for k in (
                            "loss",
                            "attempts",
                            "hits",
                            "reward",
                            "kl",
                            "value_before",
                            "value_after",
                            "command_rms",
                        )
                    },
                )
            )
    write("learning", metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exp", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    export(a.exp, a.out)
