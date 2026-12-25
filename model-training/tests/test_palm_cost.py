import os
import unittest
from pathlib import Path
import numpy as np
from palm_cost import sample
from arm_domain import Pair


class WristWork(unittest.TestCase):
    @unittest.skipUnless(os.getenv("TSM_DIR"), "donor")
    def test_derivatives(self):
        p = Pair(Path(os.environ["TSM_DIR"]), True)
        for side in "rl":
            for wrist in [(0.0, 0.0), (0.08, 0.14), (-0.1, -0.28)]:
                q = dict(zip(("deviation_" + side, "flexion_" + side), wrist))
                _, J, _, A = sample(p, side, q)
                for j, k in enumerate(q):
                    h = 1e-6
                    u, _, v, _ = sample(p, side, q | {k: q[k] + h})
                    x, _, y, _ = sample(p, side, q | {k: q[k] - h})
                    np.testing.assert_allclose((u - x) / (2 * h), J[:, j], atol=1e-8)
                    np.testing.assert_allclose((y - v) / (2 * h), A[:, j], atol=1e-8)
