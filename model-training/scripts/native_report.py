"""Paired native benchmarks. Historical cone and analytic baselines are diagnostic only."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from contact_reference import slide
from native_contact import slider


def save(dest, key, rows):
    with (dest / (key + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: format(v, ".9g") if isinstance(v, float) else v
                    for k, v in row.items()
                }
            )


def compare():
    for mu in (0.3, 0.8, 1.0):
        for speed in (0.0, 1.0):
            for ms in (2, 1, 0.5):
                ref = np.array(list(slide("analytic", ms, mu, speed)))
                for mode in ("cone", "pyramidal", "elliptic"):
                    t = np.array(
                        list(
                            slide(mode, ms, mu, speed)
                            if mode == "cone"
                            else slider(ms, mu, speed, mode)
                        )
                    )
                    yield dict(
                        mu=mu,
                        speed=speed,
                        ms=ms,
                        mode=mode,
                        top_mm=t[:, 1].max(),
                        bottom_mm=t[:, 1].min(),
                        x_mm=t[-1, 2],
                        target_mm=ref[-1, 2],
                        peak_dx_mm=max(abs(t[:, 2] - ref[:, 2])),
                    )


def hand():
    from floor_grip import model, run

    for side in "rl":
        for cone in [False, True]:
            for ms in [1, 0.5]:
                m = model(side, 10, wrist=True)
                row = run(m, side, ms, hard=False, ellipse=cone)
                row.pop("trace")
                yield row


def report(root, dest):
    save(dest, "slider", list(compare()))
    summary = []
    track = []
    limits = []
    for name in ["native14", "pair14_1", "pair14_0.5", "pair14_0.25"]:
        data = list(map(json.loads, (root / name).read_text().splitlines()))
        if len(data) != (6 if name == "native14" else 2):
            raise ValueError(name)
        for a in data:
            t = np.array(a["trace"])
            key = dict(cone=a["cone"], ms=a["ms"], added=a["extra"], ms_end=t[-1, 0])
            summary.append(
                dict(
                    **key,
                    z_mm=t[-1, 1],
                    foot_gap_mm=min(t[:, 2]),
                    curve_deg=max(t[:, 3]),
                    curve_mm=max(t[:, 4]),
                    SC_deg=t[-1, 7],
                    SC_abs_Nms=t[-1, 8],
                    all_limits_Nms=sum(a["limits"].values())
                    if name != "native14"
                    else None,
                )
            )
            if name != "native14":
                for axis, value in a["limits"].items():
                    limits.append(dict(**key, axis=axis, absolute_Nms=value))
                for row in t[:: round(10 / a["ms"])]:
                    track.append(
                        dict(
                            **key,
                            **dict(
                                zip(
                                    "t z_mm gap_mm angular_deg linear_mm speed_mixed max_base_N SC_deg SC_abs_Nms".split(),
                                    row,
                                    strict=True,
                                )
                            ),
                        )
                    )
    save(dest, "body", summary)
    save(dest, "track", track)
    save(dest, "limits", limits)


if __name__ == "__main__":
    root, dest = map(Path, sys.argv[1:3])
    if "hand" in sys.argv:
        save(dest, "hand", list(hand()))
    else:
        report(root, dest)
