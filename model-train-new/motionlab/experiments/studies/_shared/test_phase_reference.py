import unittest
from types import SimpleNamespace

import numpy as np

from motionlab.data.web import TRACK_NAMES
from motionlab.experiments.studies._shared.phase_reference import ProgressReference
from motionlab.experiments.studies._shared.reward import direction_only_reward


def library():
    # Synthetic clips share a physical path, but spend different times on it.
    m = SimpleNamespace(
        joint=lambda name: SimpleNamespace(qposadr=[TRACK_NAMES.index(name)])
    )
    durations = (100, 200)
    angles, inputs = [], []
    for steps in durations:
        u = np.arange(steps + 1) / steps
        depth = np.maximum(0, 1 - abs(2 * u - 1))
        x = np.zeros((steps + 19, 81))
        x[:, -3] = 0.5
        x[: steps + 1, -4] = -0.5 * depth
        inputs.append(x)
        q = np.zeros((251, len(TRACK_NAMES)))
        q[: steps + 1] = depth[:, None] * np.arange(1, 11)
        angles.append(q)
    web = {
        "stand": np.zeros(10),
        "reset": np.tile(np.r_[100, np.zeros(14)], (2, 1)),
        "track_names": TRACK_NAMES,
        "train_clips": np.array([[100, n, n + 51] for n in durations]),
        "train_angles": np.array(angles),
        "train_x": np.concatenate(inputs),
        "reset_ref": np.array([[0, 0], [1, 0]]),
    }
    return m, web


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.ref = ProgressReference(*library(), 2)

    def cues(self, previous, depth, velocity, peak, rise=0):
        rows, age = np.array([0, 1]), np.array([12, 180])
        prev = {"depth": np.full(2, previous)}
        cur = {"depth": np.full(2, depth), "v": np.tile([0, 0, velocity], (2, 1))}
        self.ref.prepare(
            rows, age, prev, cur, np.full(2, 100), np.full(2, peak), np.full(2, rise)
        )
        target, active = self.ref.at(rows, age)
        old, _ = self.ref.at(rows, age - 1)
        # Different tempo and age cannot change the reward for the same transition.
        np.testing.assert_array_equal(target[0], target[1])
        np.testing.assert_array_equal(old[0], old[1])
        self.assertEqual(active[0], active[1])
        return target - old, active

    def test_descent_and_ascent(self):
        down, active = self.cues(21, 22, -100, 21)
        self.assertTrue(active.all())
        self.assertTrue((down > 0).all())
        up, active = self.cues(98, 97, 100, 100, 0.02)
        self.assertTrue(active.all())
        self.assertTrue((up < 0).all())
        self.assertTrue(
            (direction_only_reward(up * 0, up, up * 0, up, active) == 0.02).all()
        )

    def test_no_pay_for_overshoot_or_repeated_progress(self):
        for state in [
            (28, 28, 0, 28),
            (28, 29, -100, 30),
            (28, 27, 100, 28),
            (88, 89, -200, 88),
            (98, 100, -200, 98),
            (100, 101, -100, 100),
            (100, 99, 100, 100, 0.03),
        ]:
            with self.subTest(state=state):
                delta, active = self.cues(*state)
                self.assertFalse(active.any())
                np.testing.assert_array_equal(delta, 0)
        # At the same depth a lower speed still permits further descent.
        self.assertTrue(self.cues(88, 89, -50, 88)[1].all())

    def test_reproducible_after_reset_or_fork(self):
        first = self.cues(43, 44, -100, 43)
        self.cues(90, 88, 200, 100, 0.1)
        replay = self.cues(43, 44, -100, 43)
        for a, b in zip(first, replay, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_reject_incomplete_training_features(self):
        m, web = library()
        web["train_x"] = web["train_x"][:-1]
        with self.assertRaises(ValueError):
            ProgressReference(m, web, 2)


def _rescore(ref, rows, age, prev, cur):
    """Use both production sign-reward consumers without advancing any policy."""
    from motionlab.experiments.studies._shared.coach import Coach

    target, active = ref.at(rows, age)
    before, _ = ref.at(rows, age - 1)
    sign = direction_only_reward(
        prev["q"][:, ref.ids], cur["q"][:, ref.ids], before, target, active
    )
    joint = Coach("B", len(age)).step(
        prev, cur, None, age, rows, ref, np.zeros_like(active), None, None
    )
    return (
        sign + joint["coordination"],
        active & (target[:, 2] - before[:, 2] > 1e-10),
        active,
    )


def audit(web, replays, standing):
    """Re-score recorded trajectories. The validation library is only loaded here."""
    import csv

    from motionlab.body.physics import mj, model
    from motionlab.data.web import track_ids
    from motionlab.experiments.studies._shared.environment import PoseReference

    m = model()
    d = mj.MjData(m)
    with np.load(web) as raw, standing.open() as fd:
        trials = list(csv.DictReader(fd))
        for split in ("train", "valid"):
            clips = raw[f"{split}_clips"]
            angles = raw[f"{split}_angles"]
            # Construct a separate library of standing starts for this audit split.
            pool = np.zeros((len(clips), m.nq + 5))
            pool[:, 0] = clips[:, 0]
            pool[:, 5 + track_ids(m)] = angles[:, 0]
            library_data = {
                "stand": raw["stand"],
                "track_names": raw["track_names"],
                "train_x": raw[f"{split}_x"],
                "train_angles": angles,
                "train_clips": clips,
                "reset": pool,
                "reset_ref": np.column_stack(
                    [np.arange(len(clips)), np.zeros(len(clips), int)]
                ),
            }
            timed = PoseReference(m, library_data)
            totals = {
                name: {
                    "split": split,
                    "reference": name,
                    "trials": 0,
                    "valid_steps": 0,
                    "crossings": 0,
                    "all_tempos_cue_knee_flexion_at_crossing": 0,
                    "any_tempo_cues_knee_flexion_at_or_beyond_goal_steps": 0,
                    "tempo_conflict_steps": 0,
                    "active_steps_mean_over_tempos": 0.0,
                    "direction_and_coordination_sum_mean_over_tempos": 0.0,
                }
                for name in ("clock", "progress")
            }
            for row in trials:
                goal = int(row["goal_mm"])
                variants = np.flatnonzero(clips[:, 0] == goal)
                if not len(variants):
                    continue
                n = int(row["valid_ms"]) // 10
                for t in totals.values():
                    t["trials"] += 1
                if not n:
                    continue
                with np.load(
                    replays / "{seed}_{arm}_{goal_mm}.npz".format(**row)
                ) as run:
                    depth = run["metrics"][:n, 2]
                    states = run["states"][: n + 1]
                    velocity = np.empty((n, 3))
                    for j, command in enumerate(run["u"][:n]):
                        mj.mj_setState(
                            m,
                            d,
                            np.r_[0.0, states[j + 1]],
                            mj.mjtState.mjSTATE_FULLPHYSICS,
                        )
                        d.ctrl[:] = command
                        mj.mj_forward(m, d)
                        mj.mj_subtreeVel(m, d)
                        velocity[j] = d.subtree_linvel[1] * 1000
                over = depth >= goal
                if int(over.any()) != int(row["reached"]):
                    raise ValueError("Mismatched depth and saved score")
                k = len(variants)
                rows = np.repeat(variants, n)
                age = np.tile(np.arange(1, n + 1), k)
                prev = {
                    "depth": np.tile(np.r_[0, depth[:-1]], k),
                    "q": np.tile(states[:-1, : m.nq], (k, 1)),
                }
                cur = {
                    "depth": np.tile(depth, k),
                    "q": np.tile(states[1:, : m.nq], (k, 1)),
                    "v": np.tile(velocity, (k, 1)),
                }
                peak = np.maximum.accumulate(prev["depth"][:n])
                rise = np.maximum.accumulate(
                    (np.minimum(peak, goal) - np.maximum(prev["depth"][:n], 0)) / goal
                )
                progress = ProgressReference(m, library_data, n * k)
                progress.prepare(
                    rows,
                    age,
                    prev,
                    cur,
                    np.full(n * k, goal),
                    np.tile(peak, k),
                    np.tile(rise, k),
                )
                for ref, t in zip((timed, progress), totals.values(), strict=True):
                    score, flex, active = (
                        v.reshape(k, n) for v in _rescore(ref, rows, age, prev, cur)
                    )
                    t["valid_steps"] += n
                    t["crossings"] += int(over.any())
                    t["all_tempos_cue_knee_flexion_at_crossing"] += int(
                        over.any() and flex[:, over.argmax()].all()
                    )
                    t["any_tempo_cues_knee_flexion_at_or_beyond_goal_steps"] += int(
                        (over & flex.any(0)).sum()
                    )
                    t["tempo_conflict_steps"] += int((np.ptp(score, 0) > 1e-9).sum())
                    t["active_steps_mean_over_tempos"] += active.sum() / k
                    t["direction_and_coordination_sum_mean_over_tempos"] += (
                        score.sum() / k
                    )
            yield from totals.values()


if __name__ == "__main__":
    import argparse
    import csv
    import sys
    from pathlib import Path

    p = argparse.ArgumentParser(description=audit.__doc__)
    p.add_argument("--web", type=Path, default=Path("runs/mix/7/web.npz"))
    p.add_argument("--replays", type=Path, default=Path("runs/mix/eval"))
    p.add_argument(
        "--standing", type=Path, default=Path("docs/results/mix-standing.csv")
    )
    args = p.parse_args()
    rows = list(audit(args.web, args.replays, args.standing))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
