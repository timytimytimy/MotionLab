"""Replay the exact same 354 excitations and compare credit at matched events."""

import argparse
from pathlib import Path

import numpy as np

from motionlab.body.physics import independent, model
from motionlab.experiments.studies._shared.coach import Coach
from motionlab.experiments.studies._shared.credit import DescentCredit
from motionlab.experiments.studies._shared.environment import Batch
from motionlab.experiments.studies._shared.intervention import muscle_groups
from motionlab.experiments.studies._shared.tracking import save
from motionlab.experiments.studies.credit.intervention import read_moments


def compare(source, out, evaluation=None):
    m = model()
    raw = dict(np.load(source / "depth/42/web.npz"))
    stand = np.flatnonzero((raw["reset"][:, 1] == 0) & (raw["reset"][:, 0] == 60))[0]
    groups = muscle_groups(m)
    groups["IP"] = np.array(
        [
            m.actuator(f"{name}_{side}").id
            for side in "rl"
            for name in ("iliacus", "psoas")
        ]
    )
    columns = [
        6 + list(independent(m)).index(m.joint(f"{j}_{side}").id)
        for j in ("hip_flexion", "knee_angle")
        for side in "rl"
    ]
    rows = []
    cases = {
        "fixed": None,
        **{
            n: source / f"recovery/eval/42_60_40_{n}.npz"
            for n in ("prior", "single", "multi")
        },
    }
    if evaluation is not None:
        cases.update({f.stem: f for f in sorted(evaluation.glob("*_[ABCD]_60.npz"))})
    for name, path in cases.items():
        recorded = name != "fixed"
        if recorded:
            with np.load(path) as episode:
                commands = episode["u"]
                expected = episode["metrics"][:, 2]
        else:
            commands = np.repeat(raw["activation"][None], 150, axis=0)
        env = Batch(
            m,
            raw,
            42,
            initial_rows=np.array([stand]),
            tracking="sign",
            coach=Coach("C", 1),
            credit=DescentCredit(1),
        )
        first = None
        muscle_window = []
        original = adjusted = progress = held = paid = 0.0
        for i, u in enumerate(commands):
            scores, done, *_ = env.step(u[None])
            if done[0]:
                break
            s = env.current
            if recorded:
                np.testing.assert_allclose(
                    s["depth"][0], expected[i], atol=1e-5, rtol=0
                )
            total = sum(float(t[0]) for t in scores.values())
            adjusted += total
            original += total - scores["withheld"][0] - scores["released"][0]
            held -= scores["withheld"][0]
            paid += scores["released"][0]
            progress += sum(
                scores[k][0] for k in ("descent", "coordination", "tracking")
            )
            # Post-hoc diagnostic only, aligned to the last 100 ms before crossing.
            muscle_window.append(read_moments(m, env.ds[0], groups, columns))
            if first is None and s["depth"][0] >= 60:
                first = i
            if first is not None and i - first in (0, 10):
                rows.append(
                    {
                        "case": name,
                        "after_ms": (i - first) * 10,
                        "ms": 10 * (i + 1),
                        "depth_mm": s["depth"][0],
                        "down_mm_s": -s["v"][0, 2],
                        "old_progress": progress,
                        "held": held,
                        "paid": paid,
                        "new_progress": progress - held + paid,
                        "old_sum": original,
                        "new_sum": adjusted,
                        **{
                            k: np.mean([v[k] for v in muscle_window[-10:]])
                            for k in (
                                "Q_activation",
                                "Q_knee_Nm",
                                "IP_activation",
                                "IP_hip_Nm",
                                "G_activation",
                                "G_hip_Nm",
                            )
                        },
                        "Q_excitation": np.mean(commands[i - 9 : i + 1, groups["Q"]]),
                        "IP_excitation": np.mean(commands[i - 9 : i + 1, groups["IP"]]),
                    }
                )
                if i - first == 10:
                    break
    if (
        len(rows) < 8
        or rows[1]["paid"] >= 0.1
        or not all(r["paid"] > rows[1]["paid"] for r in rows[3:8:2])
    ):
        raise RuntimeError("Negative control or observed braking failed to separate")
    save(out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--evaluation",
        type=Path,
        help="Also inspect PPO runs with valid 60 mm crossings",
    )
    args = p.parse_args()
    compare(**vars(args))
