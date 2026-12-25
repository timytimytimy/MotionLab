import csv
import unittest
from pathlib import Path

import mujoco as mj
import numpy as np
from impulse_audit import momentum
from impulse_summary import check


class TestImpulse(unittest.TestCase):
    def test_free_translation(self):
        m = mj.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".1" mass="2"/><body pos=".2 0 0"><geom type="sphere" size=".1" mass="1"/></body></body></worldbody></mujoco>'
        )
        d = mj.MjData(m)
        d.qvel[:] = [1, 2, 3, 0, 0, 1]
        mj.mj_forward(m, d)
        p, _ = momentum(m, d)
        np.testing.assert_allclose(p, [3, 6.2, 9])

    def test_missing_and_spurious(self):
        with (
            Path(__file__).resolve().parents[1] / "handbook/cpu-v48/impulse.csv"
        ).open() as f:
            rows = list(csv.DictReader(f))
        check(rows)
        with self.assertRaises(ValueError):
            check(rows[:-1])
        with self.assertRaises(ValueError):
            check(rows + [rows[0]])
        with self.assertRaises(AssertionError):
            check([dict(rows[0], support_z_Ns=0)] + rows[1:])
