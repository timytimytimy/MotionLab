import unittest
from unittest.mock import Mock

import numpy as np
import torch
from compat_feedback import Compatible
from force_swap import swaps
from knee_impulse import summarize
from live_feedback import TERMS


class Tests(unittest.TestCase):
    def test_swap(self):
        a = torch.arange(354)[None]
        b = -(a + 1)
        m = swaps(a, b)
        torch.testing.assert_close(m.diagonal(), b[0])
        self.assertTrue(((m != a).sum(1) == 1).all())
        self.assertEqual(a[0, 0], 0)
        with self.assertRaises(ValueError):
            swaps(b, b[:, :350])

    def test_isolation(self):
        stub = Mock()
        stub.actor.legacy_forward.return_value = torch.ones(1, 438) * 0.1
        old = [
            torch.zeros(1, w)
            for w in [5, 82, 6, 82, 354, 354, 354, 354, 354, 4, 48, 48, 96]
        ]
        new = [x + 5 for x in old]
        stub.read.return_value = old, new, [torch.zeros(1, 204), torch.zeros(1, 64)]
        _, actual, _ = Compatible.infer(stub, None, None, None, None)
        self.assertEqual(list(actual), list(TERMS))
        self.assertEqual(actual["muscle_force"][0, 0], 5)
        self.assertEqual(stub.actor.legacy_forward.call_args.args[0].count_nonzero(), 0)
        new[6][0, 0] = float("nan")
        with self.assertRaises(ValueError):
            Compatible.infer(stub, None, None, None, None)

    def test_impulse(self):
        x = np.zeros((100, 8, 3))
        x[:, 1, 2] = 0.75
        x[:, 2, 2] = -1
        x[:, 0, 2] = -0.25
        out = list(summarize(x, 1, "synthetic"))
        self.assertEqual(len(out), 12)
        self.assertEqual(out[-1]["delta_Ns"], -25)
        x[-1, 0, 2] += 1
        with self.assertRaises(AssertionError):
            list(summarize(x, 1, "synthetic"))
        with self.assertRaises(ValueError):
            list(summarize(x[:-1], 1, "synthetic"))
