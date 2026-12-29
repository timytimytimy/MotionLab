import unittest

import numpy as np

from motionlab.body.subjects import build
from motionlab.infra.decisions import native_trials


class Scheduling(unittest.TestCase):
    def test_mixed_retirements_preserve_every_physics_readout(self):
        m = build()
        initial = np.r_[m.qpos0, np.zeros(m.nv + m.na)]
        starts = np.tile(initial, (11, 1))
        starts[:4, 2] = 0.4
        starts[:4, 3:7] = [2**-0.5, 2**-0.5, 0.0, 0.0]

        def collect(shards):
            values = np.random.default_rng(191).random((4, 11, m.nu)) * 0.12
            schedule = iter(values)
            seen = []

            def forward(x):
                seen.append(x.copy())
                return next(schedule)

            r, t = native_trials(
                [m] * 11, starts, forward, block=4, period=13, workers=3, shards=shards
            )
            return seen, r, t

        a, b, c = collect(1)
        self.assertGreater(len(set(len(row["u"]) for row in b)), 1)
        for factor in (2, 4):
            x, y, z = collect(factor)
            np.testing.assert_array_equal(a, x)
            for j, k in zip(b, y, strict=True):
                for key in j:
                    np.testing.assert_array_equal(j[key], k[key])
            for k in ("decisions", "steps", "workers"):
                self.assertEqual(c[k], z[k])
            self.assertEqual(z["scheduling_groups"], min(3 * factor, 11))
        with self.assertRaises(ValueError):
            collect(0)
