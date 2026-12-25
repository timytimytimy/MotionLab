import unittest

from pre_rl_review import ROOT, diagnostic, exact


class Review(unittest.TestCase):
    def test_inventory(self):
        for rows in [[], [{"k": 2}], [{"k": 1}, {"k": 1}]]:
            with self.assertRaises(ValueError):
                exact(rows, ["k"], [(1,)])

    def test_frozen_back(self):
        self.assertEqual(
            diagnostic(ROOT / "handbook" / "cpu-v111"),
            {
                "poses": 40,
                "bilateral": 12,
                "trials": 24,
                "min_residual_Nm": 0.680480938,
            },
        )
