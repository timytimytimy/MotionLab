"""Synthetic event and gradient evidence. No calibration defaults."""

import csv
import sys
from dataclasses import replace
from pathlib import Path

import torch
from r1_progress import advance
from r1_window import window
from squat_judge import Interval, Judge, Spec


def report(dst):
    dst.mkdir(parents=True, exist_ok=True)
    spec = Spec("synthetic", 100, 0, -0.01, 0.04, 0.05, 0.1, 0.02, 0.1)
    top = Interval(
        (-0.4, -0.4), (0.0,) * 4, 0.0, 0.0, (True, True), True, False, True, 0.0, True
    )
    with (dst / "events.csv").open("w", newline="") as out:
        wr = csv.writer(out, lineterminator="\n")
        wr.writerow(
            "case,tick,depth_left,depth_right,event,hard,lock,old_phi,old_delta,window_phi,window_delta".split(
                ","
            )
        )
        for case in ("full", "shallow", "alternate", "drop"):
            j = Judge(spec)
            j.step(top)
            m = p = torch.zeros(1, dtype=torch.double)
            history = torch.full((1, spec.dwell - 1), -torch.inf, dtype=m.dtype)
            hit = torch.tensor([False])
            q = p
            for i in range(1, 601):
                u = min(1.0, i / 100, max(0.0, (220 - i) / 100))
                h = -0.4 + (0.35 if case == "shallow" else 0.42) * u
                d = (h, h)
                if case == "alternate" and h >= 0:
                    d = (h, -0.005) if i % 2 else (-0.005, h)
                x = replace(
                    top,
                    depth=d,
                    extension=(u,) * 4,
                    torso_speed=0.0 if i >= 220 else 0.2,
                    retained=not (case == "drop" and i == 269),
                )
                e = j.step(x, command=i == 1)
                m, p, r = advance(
                    torch.tensor([d], dtype=p.dtype),
                    m,
                    p,
                    m * 0 + 0.4,
                    0.997,
                    torch.tensor([not e.bootstrap]),
                )
                history, hit, q, dq = window(
                    torch.tensor([d], dtype=m.dtype),
                    m * 0 + 0.4,
                    history,
                    hit,
                    q,
                    0.997,
                    torch.tensor([not e.bootstrap]),
                )
                if hit.item() != (e.bottom and e.bootstrap):
                    raise AssertionError("event mismatch")
                if i % 25 == 0 or e.reward or i in (219, 220, 268):
                    wr.writerow(
                        [
                            case,
                            i,
                            *[round(v, 5) for v in d],
                            e.status,
                            e.reward,
                            e.locked,
                            round(p.item(), 8),
                            round(r.item(), 8),
                            round(q.item(), 8),
                            round(dq.item(), 8),
                        ]
                    )
                if not e.bootstrap:
                    break


if __name__ == "__main__":
    report(Path(sys.argv[1]))
