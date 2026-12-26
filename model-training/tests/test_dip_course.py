import unittest

import numpy as np
import torch
from dip_course import advance, potential, schedule, segment


class Course(unittest.TestCase):
    def test_first_exit_is_certified_before_masked_tail(self):
        from types import SimpleNamespace

        from dip_batch import first_exit

        c = SimpleNamespace(
            limited=torch.tensor([True, False]),
            range=torch.tensor([[-1.0, 1.0], [0.0, 0.0]]),
        )
        q = torch.zeros(6, 9)
        q[:, 7] = torch.tensor([1.1, -1.2, 1.0, 2.0, 2.0, float("nan")])
        q[:, 8] = 5
        errors = torch.zeros(6, 2)
        errors[3, 0] = 1
        errors[4, 1] = float("nan")
        bounds = torch.ones(2)
        event = first_exit(torch.zeros(6, dtype=torch.bool), q, c, errors, bounds)
        self.assertEqual(event.tolist(), [True, True, False, False, False, False])
        # Later rejected computations cannot turn an earlier clean exit
        # into solver failure or certify an earlier numerical failure.
        tail = first_exit(event, q.zero_(), c, errors.fill_(1), bounds)
        self.assertTrue(torch.equal(tail, event))

    def test_solver_discards_only_unverified_decision(self):
        s = np.array([[1.0], [2.0], [np.nan]])
        z = np.array([[0.1], [0.2]])
        r = np.array([0.1, np.nan])
        row, d = segment(s, z, r, 16, "solver")
        self.assertTrue(row["cut"])
        self.assertEqual(row["steps"], 1)
        self.assertEqual(d["states"][-1, 0], 2)
        self.assertIsNone(segment(s, z, r, 10, "solver"))

    def test_range_terminal_does_not_bootstrap(self):
        s = np.array([[1.0], [2.0], [np.nan]])
        row, d = segment(s, np.ones((2, 1)), np.array([0.2, -2.0]), 13, "range")
        self.assertFalse(row["cut"])
        self.assertTrue(np.isfinite(d["states"]).all())
        self.assertEqual(d["rewards"][-1], -2.0)
        self.assertEqual(row["steps"], 2)

    def test_fall_and_timeout(self):
        for reason in ["fall", "timeout"]:
            row, _d = segment(
                np.ones((3, 1)), np.ones((2, 1)), np.array([0.0, -2.0]), 20, reason
            )
            self.assertEqual(row["cut"], reason == "timeout")
            self.assertEqual(row["steps"], 2)

    def test_levels(self):
        self.assertEqual(advance(2, [0.7], 0.8), (3, []))
        self.assertEqual(advance(2, [0.1], 0.12), (1, []))
        self.assertEqual(advance(0, [0], 0), (0, [0, 0]))
        jobs = schedule(256, 2, 7, 0)
        self.assertEqual(jobs, schedule(256, 2, 7, 0))
        self.assertIn(44, {d for d, _, _ in jobs[:256]})
        self.assertIn(35, {d for d, _, _ in jobs[:256]})
        self.assertEqual(jobs[256:], schedule(256, 4, 7, 2)[256:])

    def test_return_progress(self):
        p = potential(
            torch.tensor([0.0, 0.02, 0.04, 0.04, 0.01, 0.0]),
            torch.tensor(0.04),
            torch.tensor([False, False, False, True, True, True]),
            torch.tensor([0, 0, 0, 0, 0, 50]),
        )
        self.assertTrue(torch.all(p.diff() > 0))
