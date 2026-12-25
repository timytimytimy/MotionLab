import unittest

import numpy as np
from body_cpu import fixture
from toe_split import Split, compiler_audit, effective, joint_audit


class Toe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = fixture()
        cls.m = s.compile()
        cls.changes, cls.alt = compiler_audit(s, cls.m)
        np.testing.assert_equal(s.compiler.boundinertia, 0.0001)

    def test_selectivity(self):
        for side in "rl":
            p = Split(self.m, side)
            x, a = p.evaluate(np.zeros(2))
            y, _ = p.evaluate(np.array([0.2, 0]))
            np.testing.assert_array_equal(x[2:], y[2:])
            self.assertTrue(np.all(x[:2] != y[:2]))
            self.assertEqual(np.linalg.matrix_rank(a), 2)
            with self.assertRaises(ValueError):
                p.evaluate(np.array([1.0, 0.0]))

    def test_match(self):
        for side in "rl":
            for row in Split(self.m, side).audit(side):
                self.assertLess(row["fd_error_mm"], 1e-6)
                self.assertLess(row["length_error_mm"], 1e-8)
                self.assertTrue(row["bidirectional"])

    def test_inertia_failure(self):
        for side in "rl":
            a = effective(self.m, side)
            b = effective(self.alt, side)
            self.assertGreater(a["ratio"], 1)
            self.assertLess(b["ratio"], 1)
            self.assertGreater(b["open_edges"], 0)
            self.assertGreater(a["fraction"], 0.98)

    def test_inventory(self):
        self.assertEqual(len(self.changes), 24)
        rows = list(joint_audit(self.m, self.alt))
        self.assertEqual(len(rows), 71)
        self.assertEqual(
            {r["joint"] for r in rows if r["fraction"] > 0.5},
            {
                n + "_" + s
                for s in "rl"
                for n in ("subtalar_angle", "mtp_angle", "ankle_angle")
            },
        )
