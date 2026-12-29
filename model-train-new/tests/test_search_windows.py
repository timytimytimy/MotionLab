import unittest
from types import SimpleNamespace
import numpy as np
import torch
from motionlab.training.trajectory_batch import search_windows


class Plant:
    def __init__(self):
        reference = dict(
            values=np.zeros((4, 1)),
            u=np.full((3, 1), 0.25),
            ticks=np.array([4, 4, 1]),
            axes=np.ones((3, 1, 1)),
        )
        self.task = SimpleNamespace(
            ref=reference,
            count=3,
            matrices=self.plan,
            delta=lambda g, e, y, late, reg: -e / reg,
        )
        self.ds = [object(), object()]
        self.baseline = np.zeros((2, 1))
        self.valid = np.ones(2, dtype=bool)
        self.prefix = np.zeros(2, dtype=int)
        self.applied = []

    def plan(self, t, shift):
        h = min(2, 3 - t)
        return np.full((2, h, 1), 0.7), np.zeros((1, h, 1))

    def forecast(self, tape, t):
        return np.transpose(tape, (1, 0, 2)), self.valid

    def advance(self, command, t):
        self.applied.append(command.copy())
        self.prefix += self.valid * self.task.ref["ticks"][t]
        self.valid[-1] = False

    def evaluate(self, ds, tape, ticks):
        return torch.as_tensor(tape).permute(1, 2, 0, 3), None


class Windows(unittest.TestCase):
    def test_device_and_native_share_one_physical_path(self):
        w = Plant()
        u, actual = search_windows(w, iterations=2)
        b = Plant()
        alt, other = search_windows(b, batch=b, iterations=2)
        np.testing.assert_array_equal(u, alt)
        np.testing.assert_array_equal(b.applied, u)
        self.assertEqual(actual["forecast_steps"], (8 * 2 + 5 + 1) * 5 * 2)
        self.assertEqual(other["dispatched_steps"], (8 + 5 + 1) * 2 * 5 * 2)
        self.assertEqual(actual["accepted_ticks"], 9 + 4)
        self.assertTrue(np.all((alt >= 0) & (alt <= 1)))
        self.assertTrue((u[1:, 0, 0] > u[1:, 1, 0]).all())

    def test_reject_nonphysical_warm_input(self):
        w = Plant()
        for x in (2.0, -1.0, np.nan):
            with self.assertRaises(ValueError):
                search_windows(w, warm=np.full((3, 2, 1), x))
        self.assertFalse(w.applied)
