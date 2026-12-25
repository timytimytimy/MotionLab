import unittest

import mujoco as mj
import numpy as np
from body_cpu import fixture
from digit_inertia import bounds, capsule, change, fingers, response


class Digits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = fixture()
        cls.host = s.compile()
        s.compiler.boundinertia = 0
        cls.raw = s.compile()

    def test_bounds(self):
        rows = list(bounds(self.host, self.raw))
        self.assertEqual(len(rows), 30)
        self.assertGreater(min(r["trace_ratio"] for r in rows), 5)
        self.assertEqual(sum(r["raw_ratio"] > 1 for r in rows), 24)

    def test_capsule(self):
        for i in fingers(self.host):
            g, values = capsule(self.host, i)
            r, h = g.size[:2]
            mass = self.host.body_mass[i]
            u = mj.MjModel.from_xml_string(
                f'<mujoco><worldbody><body><freejoint/><geom type="capsule" size="{r} {h}" mass="{mass}"/></body></worldbody></mujoco>'
            )
            np.testing.assert_allclose(
                sorted(values), sorted(u.body_inertia[1]), rtol=1e-10, atol=1e-16
            )

    def test_response(self):
        m = fixture().compile()
        change(m, True, False)
        np.testing.assert_array_equal(m.body_mass, self.host.body_mass)
        np.testing.assert_array_equal(m.geom_pos, self.host.geom_pos)
        for tag, u in [("host", self.host), ("shape_no_rotor", m)]:
            rows = list(response(u, tag, 1))
            self.assertEqual(len(rows), 20)
            self.assertTrue(all(r["tangent_mass_g"] > 0 for r in rows))
