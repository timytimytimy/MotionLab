"""Compact evidence from CPU12 JSONL runs. Refuse truncated inputs."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path


def report(src, dest):
    dest.mkdir(parents=True, exist_ok=True)

    def read(name, n):
        rows = list(map(json.loads, (src / name).read_text().splitlines()))
        if len(rows) != n:
            raise ValueError(name)
        return rows

    def save(name, rows):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (dest / (name + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, keys, lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow(
                    {
                        k: format(x, ".8g") if isinstance(x, float) else x
                        for k, x in r.items()
                    }
                )

    for key, n in [
        ("vary", 320),
        ("torso", 210),
        ("arm", 378),
        ("sw", 18),
        ("reach", 402),
    ]:
        save(key, read(key + "12", n))
    body = []
    traces = []
    shoulders = []
    gaps = []
    for base in ("linked", "free"):
        for suf, n in [("b", 12), ("rec", 9), ("hold", 2), ("feedback", 2)]:
            for a in read(base + "." + suf + "12", n):
                track = a.pop("trace")
                a.setdefault("duration_ms", track[-1][0])
                body.append(
                    dict(
                        a,
                        z_mm=track[-1][1],
                        T12_deg=track[-1][3],
                        last_sample_ms=track[-1][0],
                    )
                )
    for run in (
        "free-feedback-1",
        "free-feedback-0.5",
        "free-recruited-1",
        "linked-feedback-1",
    ):
        a = read(run + ".cap", 1)[0]
        for t, z, N, fe, v, ac in a["trace"][::10]:
            traces.append(
                dict(
                    run=run,
                    t_ms=t,
                    z_mm=z,
                    ground_N=N,
                    T12_deg=fe,
                    speed_m_s=v,
                    AC_deg=ac,
                )
            )
        for axis, (low, high, end, lo, hi) in a.get("shoulders", {}).items():
            shoulders.append(
                dict(
                    run=run,
                    axis=axis,
                    min_rad=low,
                    max_rad=high,
                    end_rad=end,
                    low=lo,
                    high=hi,
                )
            )
        for muscle, gap in a["inside"].items():
            gaps.append(dict(run=run, muscle=muscle, min_gap_mm=gap))
        if run.endswith("0.5"):
            track = a.pop("trace")
            for k in ["inside", "il_switches", "shoulders"]:
                a.pop(k)
            body.append(
                dict(
                    a,
                    z_mm=track[-1][1],
                    T12_deg=track[-1][3],
                    last_sample_ms=track[-1][0],
                )
            )
    for name, rows in [
        ("body", body),
        ("track", traces),
        ("shoulders", shoulders),
        ("inside", gaps),
    ]:
        save(name, rows)
    hand = []
    digits = []
    commands = []
    for s in "rl":
        for suffix, n in [("new", 8), ("pred", 6), ("stress", 3), ("dig", 2)]:
            for a in read(s + "." + suffix + "12", n):
                log = a.pop("log")
                a.pop("trace")
                for i, (normal, vertical) in enumerate(a.pop("digits", [])):
                    digits.append(
                        dict(
                            side=s,
                            tied=a["tie"],
                            digit=i,
                            normal_N=normal,
                            vertical_N=vertical,
                        )
                    )
                for mode in dict.fromkeys(x["mode"] for x in log):
                    rows = [x for x in log if x["mode"] == mode]
                    if len(rows) != (175 if a["closed"] else 35):
                        raise ValueError("incomplete control trace")
                    counts = Counter(x["status"] for x in rows)
                    hand.append(
                        dict(
                            series=suffix,
                            mode=mode,
                            **a,
                            **counts,
                            max_deficit_Nm=max(
                                (x["deficit_Nm"] for x in rows if "deficit_Nm" in x),
                                default=None,
                            ),
                        )
                    )
                    if suffix == "pred" and a["kg"] == 10 and a["step_ms"] == 1:
                        for x in rows:
                            if x["t"] in [300, 500, 700, 1500]:
                                commands.append(
                                    dict(side=s, ms=x["t"], **x["commands"])
                                )
    save("hand", hand)
    save("digits", digits)
    save("targets", commands)


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
