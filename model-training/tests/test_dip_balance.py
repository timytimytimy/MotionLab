"""Recovery controls, causal signal timing and force redistribution."""

import unittest

import numpy as np


class BalanceTests(unittest.TestCase):
    def test_capture(self):
        from dip_balance import capture

        self.assertEqual(capture(0.12, 0.0, 0.8, 9.81), 0.12)
        self.assertAlmostEqual(capture(0.1, -0.4, 1.0, 4.0), -0.1)
        x0 = -0.04
        self.assertLess(2 * capture(x0, -0.1, 1.0, 9.81) - x0, x0)

    def test_change_of_origin(self):
        from dip_balance import pivot

        p = pivot(0.03, 0.9, 0.1, -0.2, 0.6, 75, 9.81, 810, 0.02)
        translated = pivot(0.53, 0.9, 0.1, -0.2, 0.6, 75, 9.81, 810, 0.52)
        self.assertAlmostEqual(p + 0.5, translated)
        self.assertAlmostEqual(
            pivot(0.0, 1.0, 0.1, 0.0, -10.0, 100, 9.81, 981, 0.0), 0.0
        )

    def test_locked_axes(self):
        from dip_reserve import span

        # Fixed sum and individually bounded tensions constrain the difference.
        A = np.array([[1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        F = np.array([0.9, 0.6, 0.4])
        bounds = span(A, F, np.zeros(3), np.ones(3), 0)
        np.testing.assert_allclose(bounds, [-0.5, 0.3, 0.5], atol=1e-10)

    def test_independent_support(self):
        from types import SimpleNamespace

        from dip_balance import Monitor

        mon = Monitor.__new__(Monitor)
        mon.rows = [
            [
                0.0,
                0.0,
                100.0,
                0.0,
                -4.0,
                0.0,
                20.0,
                30.0,
                30.0,
                20.0,
                0.0,
                0.0,
                0.0,
                0.0,
                -0.1,
                0.15,
            ]
        ] * 2
        mon.e = SimpleNamespace(
            elapsed=1,
            z0=1.0,
            m=SimpleNamespace(opt=SimpleNamespace(timestep=0.005)),
            com=np.array([0.04, 0, 1.0]),
            vcom=np.zeros(3),
            fk=SimpleNamespace(body=lambda k: SimpleNamespace(xpos=np.zeros(3))),
        )
        mon.clock = SimpleNamespace(rows=[{"torso_peak_rad_s": 0.0}] * 2)
        mon.mass = 10.0
        mon.gravity = 10.0
        mon.first = {}
        mon.ground0 = 0.0
        mon.tau0 = None
        row = mon.summarize(
            {
                "support_N": 100.0,
                "bottom": False,
                "momentum_error_Ns": 0.0,
                "stable": True,
                "knee": 0.2,
                "slip_m": 0.0,
            },
            0.0,
        )
        self.assertAlmostEqual(row[5], 40.0)
        self.assertEqual(row[2], row[5])
        self.assertEqual(mon.rows, [])
        self.assertEqual(mon.first, {})

    def test_published(self):
        from pathlib import Path

        from balance_review import load, validate

        folder = Path(__file__).resolve().parents[1] / "handbook" / "cpu-v147"
        run = load(folder, "dip-upright-0.5")
        validate(run)
        run["trace"][-1][12] += 1
        with self.assertRaisesRegex(ValueError, "load split"):
            validate(run)
        run = load(folder, "dip-upright-0.5")
        run["success"] = True
        with self.assertRaisesRegex(ValueError, "recovery status"):
            validate(run)

    def test_direction(self):
        from pathlib import Path

        from balance_review import load, match
        from dip_direction import bounded

        base = np.array([0.99, 0.5, 0.02])
        delta = bounded(base, np.array([1.0, -1.0, -1.0]), 0.3)
        self.assertAlmostEqual(np.linalg.norm(delta), 0.3)
        self.assertTrue(np.all((base + delta >= 0) & (base + delta <= 1)))
        with self.assertRaisesRegex(ValueError, "insufficient"):
            bounded(base, np.zeros(3), 0.2)
        folder = Path(__file__).resolve().parents[1] / "handbook" / "cpu-v147"
        cases = load(folder, "directions")["runs"]
        match(cases)
        cases["open-synergy"]["trace"][1][3] += 0.00001
        with self.assertRaisesRegex(ValueError, "matched amplitude"):
            match(cases)
