import unittest
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from joint_stops import EndStops


class TestStops(unittest.TestCase):
    def setUp(self):
        self.m = mj.MjModel.from_xml_string("""<mujoco><compiler angle="radian"/>
        <worldbody><body><joint name="ankle_angle_r" range="-1 1" damping="1"/>
        <joint name="b" axis="1 0 0" range="-1 1"/>
        <geom type="sphere" size=".1"/></body></worldbody></mujoco>""")
        self.d = mj.MjData(self.m)
        self.stops = EndStops(self.m, np.arange(2))

    def advance(self, force):
        m, d = self.m, self.d
        h = m.opt.timestep
        A = np.array([[2.0, 0.3], [0.3, 1.0]])
        sol = SimpleNamespace(x=np.linalg.solve(A, force))
        new = self.stops.solve(m, d, A, np.eye(2), sol, lambda a: A @ a - force)
        np.testing.assert_allclose(A @ new.x - force, self.stops.force, atol=1e-9)
        d.qvel[:] += h * np.linalg.solve(A + h * np.diag(m.dof_damping), A @ new.x)
        self.stops.audit(m, d, d.qvel)
        mj.mj_integratePos(m, d.qpos, d.qvel, h)

    def test_impact_motion_and_release(self):
        for sign in (-1, 1):
            self.d.qpos[:] = [sign * 0.999, 0]
            self.d.qvel[:] = [sign, 1]
            self.advance([0, 0])
            self.assertAlmostEqual(self.d.qpos[0], sign)
            self.assertGreater(self.d.qpos[1], 0)
            self.assertLess(sign * self.stops.force[0], 0)
            self.assertLess(self.stops.events[-1][-1], 0)
            self.advance([sign, 0])
            self.assertAlmostEqual(self.d.qpos[0], sign)
            self.advance([-10 * sign, 0])
            self.assertLess(abs(self.d.qpos[0]), 1)
            np.testing.assert_array_equal(self.stops.force, 0)

    def test_report_distinguishes_near_from_active(self):
        self.d.qpos[0] = 0.999
        self.advance([0.0, 0.0])
        r = self.stops.foot_report(self.m)
        self.assertEqual(r["substeps"], 1)
        self.assertEqual(r["joints"]["ankle_angle_r"]["stop_rows"], 0)
        self.d.qvel[0] = 1.0
        self.advance([0.0, 0.0])
        self.assertEqual(
            self.stops.foot_report(self.m)["joints"]["ankle_angle_r"]["stop_rows"], 1
        )
        # Arrival at the bound and arrest of residual speed take separate substeps.
        self.advance([0.0, 0.0])
        self.advance([-10.0, 0.0])
        self.assertLess(self.d.qpos[0], 1.0)
        r = self.stops.foot_report(self.m)
        self.assertEqual(r["substeps"], 4)
        a = r["joints"]["ankle_angle_r"]
        self.assertAlmostEqual(a["peak_deg"], np.degrees(1.0))
        self.assertEqual(a["stop_rows"], 2)

    def test_both_limits(self):
        self.d.qpos[:] = [1, -1]
        self.advance([2, -3])
        np.testing.assert_allclose(self.stops.force, [-2, 3])
        np.testing.assert_allclose(self.d.qpos, [1, -1])

    def test_hard_surface_slide_and_release(self):
        from joint_stops import ContactStops

        m, d = self.m, self.d
        m.dof_damping[:] = 0
        surface = SimpleNamespace(
            J=np.eye(2), gaps=np.array([0.001, 0.5]), advance=np.eye(2)
        )
        stops = ContactStops(m, np.arange(2), surface)
        d.qvel[:] = [-1, 0.5]
        sol = stops.solve(
            m,
            d,
            np.eye(2),
            np.eye(2),
            SimpleNamespace(x=np.zeros(2)),
            lambda x: x.copy(),
        )
        v = d.qvel + m.opt.timestep * sol.x
        self.assertAlmostEqual(surface.gaps[0] + m.opt.timestep * v[0], stops.clearance)
        self.assertAlmostEqual(v[1], 0.5)
        stops.audit(m, d, v)
        self.assertLess(stops.contacts[0][3], 0)
        d.qvel[0] = 1.0
        stops.solve(
            m,
            d,
            np.eye(2),
            np.eye(2),
            SimpleNamespace(x=np.zeros(2)),
            lambda x: x.copy(),
        )
        np.testing.assert_array_equal(stops.force, 0)
