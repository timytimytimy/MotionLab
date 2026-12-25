import os
import unittest
from pathlib import Path

import numpy as np
from plate_pair import SOURCES, assign, audit, verify


class Plate(unittest.TestCase):
    def setUp(self):
        self.p = dict(
            corners=np.array([[0, 1, 1, 0], [0, 0, 1, 1], [0, 0, 0, 0]], float),
            unit_position="mm",
            unit_force="N",
            unit_moment="Nmm",
            force=np.tile([[0], [0], [10]], (1, 8)),
            moment=np.zeros((3, 8)),
            Tz=np.zeros((3, 8)),
            center_of_pressure=np.tile([[0.5], [0.5], [0]], (1, 8)),
        )

    def test_map(self):
        p = self.p
        q = dict(p, corners=p["corners"] + np.array([[2], [0], [0]]))
        a = np.array([[0.5, 0.5]])
        b = a + [2, 0]
        self.assertEqual(assign([q, p], [a, b]), [1, 0])
        for plates, feet in [
            ([p, q], [a, a]),
            ([p, q], [a, b + [0.5, 0]]),
            ([p, p, q], [a, b]),
            ([p, q], [np.vstack([a, b]), b]),
        ]:
            with self.assertRaises(ValueError):
                assign(plates, feet)

    def test_moment(self):
        self.assertEqual(verify(self.p, 1), 0)
        for change in [
            dict(unit_force="kg"),
            dict(force=np.zeros((3, 8))),
            dict(moment=np.ones((3, 8))),
        ]:
            with self.assertRaises(ValueError):
                verify(dict(self.p, **change), 1)

    @unittest.skipUnless(os.getenv("D0_GROUND"), "needs development calibration")
    def test_real(self):
        for n in SOURCES:
            rows = list(
                audit(
                    Path(os.environ["D0_GROUND"])
                    / n.rsplit("_squat_", 1)[0]
                    / (n + ".c3d")
                )
            )
            self.assertEqual(len(rows), 6)
            self.assertEqual(
                {(r["side"], r["plate"]) for r in rows}, {("l", 1), ("r", 2)}
            )
            for rep in (1, 2, 3):
                self.assertAlmostEqual(
                    sum(r["share"] for r in rows if r["rep"] == rep), 1
                )
