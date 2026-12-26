import unittest

import numpy as np
from lift_capacity import fit_forces
from lift_receipt import clear_step, clearance, summarize
from lift_station import fixture


class TransferTest(unittest.TestCase):
    def test_roots_are_hard_constraints(self):
        M = np.zeros((7, 1))
        M[6, 0] = 1
        y = np.array([0, 0, 5, 0, 0, 0, 3.0])
        J = np.zeros((13, 2))
        J[2] = [1, -1]
        J[9, 1] = 1.0
        load = np.array([0.0, 0.0, 2.0, 0.0, 0.0, 0.0])
        x, f, err = fit_forces(M, y, J, load)
        np.testing.assert_allclose(x, [1.0], atol=1e-6)
        np.testing.assert_allclose(f, [7.0, 2.0], atol=1e-6)
        self.assertAlmostEqual(err, 2, places=6)
        with self.assertRaises(ValueError):
            fit_forces(M, y, J, -load)

    def test_tilt(self):
        gear, m, d = fixture(5, 0.0005)
        self.assertAlmostEqual(clearance(m, d, gear), 0.0)
        d.qpos[-5] += 0.001
        self.assertAlmostEqual(clearance(m, d, gear), 1.0)
        t = np.pi / 4 + 0.001
        d.qpos[-4:] = [np.cos(t), np.sin(t), 0, 0]
        self.assertLess(clearance(m, d, gear), 0)

    def test_no_false_release(self):
        row = {
            "axes": "",
            "start_gap_mm": 0.2,
            "end_gap_mm": 0.3,
            "block_l": 0.0,
            "block_r": 0.0,
            "left": 32.0,
            "right": 22.0,
            "remote_mm": 0.0,
            "back": 0.0,
        }
        self.assertTrue(clear_step(row))
        for k, v in (
            ("axes", "elbow"),
            ("start_gap_mm", 0.0),
            ("end_gap_mm", -0.001),
            ("block_l", 0.0001),
            ("block_r", 5.0),
            ("right", 0.0),
            ("left", 0.0),
            ("remote_mm", 0.1),
            ("back", 0.1),
        ):
            self.assertFalse(clear_step({**row, k: v}))
        with self.assertRaises(ValueError):
            summarize([{"axes": "bad"}, row], 5)

    def test_receipt_rejects_corruption(self):
        from lift_verify import BASE, read, verify_trace

        summary = read(BASE, "refine")
        steps = read(BASE, "refine_steps")
        verify_trace(steps, summary)
        for field, value in (("error_Ns", "nan"), ("end_gap_mm", "inf"), ("ms", "0")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_trace([{**steps[0], field: value}, *steps[1:]], summary)
        with self.assertRaises(ValueError):
            verify_trace([*steps, steps[-1]], summary)
        with self.assertRaises(ValueError):
            verify_trace(steps, [*summary[:-1], {**summary[-1], "simultaneous_ms": "0"}])
