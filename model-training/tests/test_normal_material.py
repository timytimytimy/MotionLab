import unittest

import mujoco as mj
import numpy as np
from impedance_curve import anchors, smooth
from normal_material import Normal, audit, slider
from probe_material import estimate


class Material(unittest.TestCase):
    def test_inverse_forward(self):
        rows = list(audit())
        self.assertEqual(len(rows), 40)
        same = [
            r
            for r in rows
            if r["mode"] == "direct"
            and r["closing_m_s"] == 0
            and r["closing_m_s2"] == 0
        ]
        np.testing.assert_allclose(
            [r["inverse_N"] for r in same], 2, rtol=0, atol=1e-10
        )
        self.assertEqual(len({r["forward_m_s2"] for r in same}), 4)

    def test_limit(self):
        for x in [np.nan, 0, -1]:
            with self.assertRaises(ValueError):
                Normal(1, 0, x)
        with self.assertRaises(ValueError):
            Normal(1, 0, 1).encode(1e-10)

    def test_anchor(self):
        for m0 in (0.5, 5):
            m = slider(m0)
            ref, imp = anchors((0.002, 1), (0.005, 6), m.body_invweight0[1, 0], 4, 1)
            m.geom_solref[:] = ref
            m.geom_solimp[:] = imp
            d = mj.MjData(m)
            for x, want in [(0.002, 1), (0.005, 6)]:
                d.qpos[0] = -x
                mj.mj_inverse(m, d)
                self.assertAlmostEqual(d.efc_force[0], want)
        self.assertEqual(smooth(0.5), 0.5)
        with self.assertRaises(ValueError):
            anchors((0.001, 2), (0.003, 3), 1, 0, 1)

    def test_domain(self):
        x = np.array([0.002, 0.003, 0.004])
        f = np.arange(1, 4)
        self.assertIsNone(estimate(x, f, 0.005))
        self.assertAlmostEqual(estimate(x, f, 0.0035), 2.5)
        with self.assertRaises(ValueError):
            estimate(x[::-1], f, 0.003)
