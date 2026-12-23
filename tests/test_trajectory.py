import unittest

import numpy as np
from src.simulation.trajectory import adaptive, ClipCache


class TrajectoryTests(unittest.TestCase):
    def test_linear_multichannel_forward_and_reverse(self):
        seen = []
        def evaluate(indices):
            seen.extend(indices)
            return [[i, i*-.5, 1] for i in indices]
        grid = np.array([63, 10.1, 0, 0, 9.5, 12, 64])
        data, ids, done = list(adaptive(64, evaluate, [1e-8]*3, grid=grid))[-1]
        self.assertTrue(done)
        self.assertEqual(len(seen), 9)
        self.assertEqual(sorted(seen), ids)
        np.testing.assert_allclose(data[:, 0], grid)
        np.testing.assert_allclose(data[:, 1], -.5*grid)

    def test_gap_not_zero_or_bridged(self):
        def read(ii):
            return [None if 8 <= i <= 16 else [i] for i in ii]
        data, ids, _ = list(adaptive(32, read, [.2]))[-1]
        self.assertTrue(np.isnan(data[8:17]).all())
        self.assertEqual(data[7,0], 7)
        self.assertEqual(data[17,0], 17)
        self.assertEqual(len(ids),len(set(ids)))

    def test_nonlinear_refines_locally_and_holds_knots(self):
        vals = np.maximum(0, 8-abs(np.arange(65)-24))**2
        data, ids, _ = list(adaptive(64, lambda ii: vals[ii,None], [.4]))[-1]
        self.assertGreater(len(ids),9)
        self.assertLess(len(ids),65)
        np.testing.assert_array_equal(data[ids,0],vals[ids])
        self.assertTrue((data >= 0).all())

    def test_reject_invalid(self):
        for v in ([np.nan], [float('inf')], [1,2]):
            with self.assertRaises(ValueError):
                list(adaptive(16, lambda ii: [v]*len(ii), [1]))

    def test_lru(self):
        c=ClipCache(2)
        c.put('a',1)
        c.put('b',2)
        self.assertEqual(c.get('a'),1)
        c.put('c',3)
        self.assertIsNone(c.get('b'))
        self.assertEqual(c.get('a'),1)
