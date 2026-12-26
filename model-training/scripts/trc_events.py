"""Negative control: a real loaded bottom may not be admitted even with a fake top label."""

import sys
from pathlib import Path

from squat_judge import Interval, Spec
from squat_transition import Review, Rules
from trc_resume import FRAMES, Rig, Shaft, Stepping, Task, save


def forged(_, info):
    tick = info["substep"] // 20
    samples = tuple((i, -0.4, -0.4) for i in range(20 * tick - 19, 20 * tick + 1))
    return Review(
        "synthetic",
        tick,
        Interval(
            (-0.4, -0.4),
            (0.0,) * 4,
            0.0,
            0.0,
            (True, True),
            True,
            False,
            True,
            0.0,
            True,
        ),
        samples,
    )


def cases(session):
    for f in FRAMES:
        task = Task(
            session,
            Spec("synthetic", 100, 0.01, -0.05, 0.03, 0.05, 0.1, 0.02, 0.1),
            Rules(10.0, 1.0, 2.0, 0.001, 0.4, 0.997),
            forged,
        )
        x = task.reset(f, 2)
        _, event, info = task.step(x[-428:])
        if (
            event.status not in ("rejected", "invalid")
            or event.reward is not None
            or event.eligible
            or session.stream is not None
        ):
            raise ValueError("accepted false initial state")
        yield {
            "frame": f,
            "status": event.status,
            "support_ticks": info["ticks"],
            "eligible": event.eligible,
            "reward": event.reward,
            "max_knee_rad": max(row["knee_peak_rad"] for row in info["support"]),
        }


if __name__ == "__main__":
    folder, lib, source, path, dest = map(Path, sys.argv[1:6])
    save(
        dest,
        "negative",
        list(
            cases(
                Stepping(
                    Rig(
                        folder,
                        lib,
                        source,
                        thumb=True,
                        equipment=Shaft(20, blades="--thorax-only" not in sys.argv),
                    ),
                    path,
                )
            )
        ),
    )
