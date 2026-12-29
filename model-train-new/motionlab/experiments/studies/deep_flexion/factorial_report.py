"""Rebuild study 76 tables from light numerical records, without loading any policy."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from .cohort import CHECK


def read(path):
    return json.loads(path.read_text())


def panel(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    data = {(r["case"], float(r["angle"])): r for r in rows}
    if len(data) != len(rows) or not rows:
        raise ValueError(f"Missing or repeated case in {path}")
    return data


def matched(old, new):
    if old.keys() != new.keys() or any(
        (old[k]["reset"], old[k]["split"]) != (new[k]["reset"], new[k]["split"])
        for k in old
    ):
        raise ValueError("Mismatched split, angle, body, stance or initial state")
    return [(old[k], new[k]) for k in old]


def tally(pairs):
    base = [int(a["atg_contact"]) for a, _ in pairs]
    test = [int(a["atg_contact"]) for _, a in pairs]
    hit = [r for _, r in pairs if int(r["atg_contact"])]

    def mid(key):
        return round(median(float(r[key]) for r in hit), 4) if hit else ""

    return dict(
        n=len(pairs),
        base=sum(base),
        hits=sum(test),
        gained=sum(y > x for x, y in zip(base, test, strict=True)),
        lost=sum(y < x for x, y in zip(base, test, strict=True)),
        before40=sum(int(r["uninterrupted_ticks"]) < 4 for _, r in pairs),
        valid500=sum(int(r["uninterrupted_ticks"]) >= 50 for _, r in pairs),
        reached=sum(int(r["reached"]) for _, r in pairs),
        stable_ticks=sum(int(r["uninterrupted_ticks"]) for _, r in pairs),
        median_depth_mm=mid("physical_prefix_peak_mm"),
        median_lumbar_deg=mid("lumbar_change_deg"),
        median_abs_depth_delta=round(
            median(
                abs(
                    float(a["physical_prefix_peak_mm"])
                    - float(b["physical_prefix_peak_mm"])
                )
                for a, b in pairs
            ),
            6,
        ),
    )


def cohorts(old, new, train, private=False):
    pairs = matched(old, new)
    if private:
        for yaw in (25, 26):
            q = [p for p in pairs if float(p[0]["angle"]) == yaw]
            yield f"held-{yaw}", q
            for j in range(4):
                yield (
                    f"held-{yaw}-band{j}",
                    [p for p in q if p[0]["split"] == f"new{j}"],
                )
    else:
        yield "original", [p for p in pairs if p[0]["split"] == "train"]
        yield "exposed", [p for p in pairs if p[0]["case"] in train]
        yield "pool", [p for p in pairs if p[0]["split"] in ("rollin", "extended")]
        yield "development", [p for p in pairs if p[0]["split"] in CHECK]
        for s in CHECK:
            yield s, [p for p in pairs if p[0]["split"] == s]


def records(root, folder, baseline, ref, private):
    source = root / folder
    conf = read(source / "protocol.json")
    if (
        conf["baseline"] != ref["base"]
        or conf["blind"] != private
        or len(baseline) != conf["cases"]
    ):
        raise ValueError("Invalid native protocol")
    for entry in read(source / "results.json"):
        name = entry["policy"]
        expected = (
            read(root / name / "summary.json")["policy"]
            if name != "base"
            else ref["base"]
        )
        if entry["digest"] != expected or name not in conf["arms"]:
            raise ValueError("Invalid evaluation digest")
        data = panel(source / (name + ".csv"))
        for part, pairs in cohorts(baseline, data, set(ref["names"]), private):
            result = tally(pairs)
            n = {"original": 70, "exposed": 72, "pool": 264, "development": 116}.get(
                part
            )
            if private:
                n = 24 if "band" in part else 96
            if n and n != result["n"]:
                raise ValueError("Incomplete native evaluation")
            yield dict(name=name, panel=part, **result)


def training(root, name, ref, old):
    folder = root / name
    cfg = read(folder / "config.json")
    summary = read(folder / "summary.json")
    curve = read(folder / "curve.json")
    if len(curve) != 16 or summary["attempts"] != 4608:
        raise ValueError("Incomplete training")
    for k in (
        "initial",
        "condition",
        "names",
        "base",
        "sources",
        "rate",
        "epochs",
        "period",
        "block",
        "dt",
        "kl",
        "horizon",
        "goal",
        "pitch",
        "replicas",
        "lanes",
        "backend",
    ):
        if cfg[k] != ref[k]:
            raise ValueError(f"Mismatched {k} in {name}")
    ids = cfg["names"]
    prior = [bool(int(old[n, 25]["atg_contact"])) for n in ids]
    if len(ids) != 72 or len(set(ids)) != len(ids):
        raise ValueError("Impaired coverage")
    counts = [0] * len(ids)
    details = []
    for i, t in enumerate(curve, 1):
        if (
            t["round"] != i
            or sum(t["condition_hits"]) != t["hits"]
            or t["kl"] > cfg["kl"] + 1e-9
        ):
            raise ValueError("Unexpected step")
        n_old = sum(v for yes, v in zip(prior, t["condition_hits"], strict=True) if yes)
        counts = [a + b for a, b in zip(counts, t["condition_hits"], strict=True)]
        scalars = {k: v for k, v in t.items() if isinstance(v, (float, int))}
        details.append(
            dict(
                name=name,
                **scalars,
                old_hits=n_old,
                new_hits=t["hits"] - n_old,
                changed_groups=sum(v > 0 for v in t["change"].values()),
            )
        )
    for k in (
        "hits",
        "decisions",
        "attempts",
        "computed_steps",
        "live_steps",
        "epochs_accepted",
    ):
        if summary[k] != sum(d[k] for d in details):
            raise ValueError(f"Wrong sum for {k}")
    row = dict(
        name=name,
        params=sum(cfg["trainable"].values()),
        groups=len(cfg["trainable"]),
        min_changed=min(d["changed_groups"] for d in details),
        sigma=cfg["sigma"],
        **summary,
        new_hits=sum(d["new_hits"] for d in details),
        new_conditions=sum(
            v > 0 and not yes for v, yes in zip(counts, prior, strict=True)
        ),
        first4=sum(d["hits"] for d in details[:4]),
        last4=sum(d["hits"] for d in details[-4:]),
        mean_rms=mean(d["rms"] for d in details),
        mean_delta=mean(d["command_rms"] for d in details),
        mean_kl=mean(d["kl"] for d in details),
    )
    by_condition = [
        dict(
            name=name,
            case=tag,
            prior=int(was),
            hits=n,
            attempts=cfg["replicas"] * len(curve),
        )
        for tag, was, n in zip(ids, prior, counts, strict=True)
    ]
    return row, details, by_condition


def write(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


def sensor_rows(root, reference):
    original = panel(root / "76-origin" / "raw.csv")
    if len(original) != 554:
        raise ValueError("Incomplete sensor comparison")
    for folder, modes in (
        ("76-origin", ("raw", "origin")),
        ("76-split", ("kinematics", "activation", "height")),
    ):
        if read(root / folder / "protocol.json")["policy"] != reference:
            raise ValueError("Unexpected observation baseline")
        for mode in modes:
            pairs = matched(original, panel(root / folder / (mode + ".csv")))
            for key, splits in (
                ("original", ("train",)),
                ("transfer", ("rollin", "extended", "test", "outside")),
                ("development", CHECK),
                ("far", ("far",)),
                ("outside", ("outside",)),
            ):
                group = [p for p in pairs if p[0]["split"] in splits]
                times = {
                    f"valid_{tick*10}ms": sum(
                        int(r["uninterrupted_ticks"]) >= tick for _, r in group
                    )
                    for tick in (4, 50, 100, 200, 400, 461)
                }
                yield dict(observation=mode, panel=key, **times, **tally(group))


def restart_rows(root, runs):
    seen = set()
    expected = {r["name"]: r for r in runs}
    for folder in ("76-restore1", "76-restore2", "76-restore3"):
        for record in read(root / folder / "checked.json"):
            if record["round"] != 16:
                continue
            key = record["name"]
            if (
                key in seen
                or record["digest"] != expected[key]["policy"]
                or record["steps"] != expected[key]["epochs_accepted"]
            ):
                raise ValueError("Restore evidence does not match training")
            seen.add(key)
            yield {k: v for k, v in record.items() if k != "start_by_case"}
    if seen != set(expected):
        raise ValueError("Missing verification of trained weights")


def report(root, out, partial=False):
    ref = read(root / "76-A7101" / "config.json")
    old = panel(root / "76-baseline" / "F6.csv")
    f6 = read(root / "76-baseline" / "results.json")
    if f6["checkpoints"]["F6"] != ref["base"] or len(old) != 450:
        raise ValueError("Different or incomplete F6 reference")
    out.mkdir(parents=True, exist_ok=True)
    main = [f"76-{arm}{seed}" for seed in (7101, 7102, 7103) for arm in "ABCD"]
    extra = ["76ref-A7101", "76-S7101", "76-T7101"]
    runs, curves, attempts, results, times = [], [], [], [], []
    for name in main + extra:
        if partial and not (root / name / "summary.json").is_file():
            continue
        row, series, cases = training(root, name, ref, old)
        curves.extend(series)
        attempts.extend(cases)
        runs.append(row)
    for folder in ["76-dev1", "76-dev2", "76-isolated", "76-blind"]:
        if partial and (
            folder == "76-blind" or not (root / folder / "results.json").is_file()
        ):
            continue
        private = folder == "76-blind"
        baseline = panel(root / folder / "base.csv") if private else old
        records_ = list(records(root, folder, baseline, ref, private))
        results.extend(records_)
        for batch in read(root / folder / "results.json"):
            times.append(dict(panel=folder, **batch["timing"]))
    if not partial:
        for key, expected in [
            ("development", main + extra),
            ("held-25", main + ["base"]),
            ("held-26", main + ["base"]),
        ]:
            if sorted(r["name"] for r in results if r["panel"] == key) != sorted(
                expected
            ):
                raise ValueError("Missing or extra enrollment")
        write(out / "study76-observations.csv", list(sensor_rows(root, ref["base"])))
        write(out / "study76-restore.csv", list(restart_rows(root, runs)))
        checks = []
        for folder in ("76-scalar", "76-extra-check"):
            log = read(root / folder / "results.json")
            with (root / folder / "scalar.csv").open() as f:
                rows = list(csv.DictReader(f))
            if log["mismatched"] or len(rows) != log["count"]:
                raise ValueError("Unresolved discrepancy with scalar evaluation")
            checks.extend(rows)
        write(out / "study76-scalar.csv", checks)
    write(out / "study76-runs.csv", runs)
    write(out / "study76-training.csv", curves)
    write(out / "study76-exposure.csv", attempts)
    write(out / "study76-native.csv", results)
    write(out / "study76-times.csv", times)
    for row in runs:
        score = {r["panel"]: r["hits"] for r in results if r["name"] == row["name"]}
        print(
            row["name"],
            round(row["total_s"], 1),
            "s",
            row["hits"],
            row["new_hits"],
            row["new_conditions"],
            [
                score.get(k)
                for k in ("original", "exposed", "development", "held-25", "held-26")
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--partial",
        action="store_true",
        help="Open results only, skip pending models and all held-out scores",
    )
    args = p.parse_args()
    report(args.root, args.out, args.partial)
