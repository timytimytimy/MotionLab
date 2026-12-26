import unittest

import mujoco as mj
import numpy as np
from lift_station import HEIGHT, TOP, cycle, fixture, horizontal


class StationTest(unittest.TestCase):
    def test_separation(self):
        for h in (0.0005, 0.00025):
            for kg in (5, 20):
                row = cycle(kg, h)
                self.assertGreater(row["air_steps"] * h, 0.09)
                self.assertEqual(row["air_max_N"], 0.0)
                self.assertEqual(row["human_on_bar"], 0.0)
            self.assertAlmostEqual(cycle(20, h, True)["bench_on_human"], 98.1, places=3)

    def test_reset(self):
        gear, m, d = fixture(5, 0.0005)
        before = d.mocap_pos.copy()
        for v in ("bench", "sumo", "low_bar", "conventional"):
            gear.select(v, horizontal(0, HEIGHT))
            gear.place(m, d, d.qpos[:-7])
            self.assertEqual(d.mocap_pos[0, 2] == TOP - 0.04, v == "bench")
            self.assertEqual(d.mocap_pos[1, 0] == 0, v in ("sumo", "conventional"))
        np.testing.assert_array_equal(before, d.mocap_pos)
        with self.assertRaises(ValueError):
            gear.select("other", horizontal(0, HEIGHT))
        with self.assertRaises(ValueError):
            gear.select("bench", np.zeros(7))

    def test_floor_rejected(self):
        gear, m, d = fixture(20, 0.0005)
        gear.select("low_bar", horizontal(0, 0.013))
        gear.place(m, d, d.qpos[:-7])
        with self.assertRaisesRegex(ValueError, "collision"):
            gear.human_force(m, d, 0.0005)

    def test_mixed_contact(self):
        gear, m, d = fixture(20, 0.0005, True)
        gear.select("conventional", horizontal(0, HEIGHT - 0.0002))
        d.qpos[:3] = [0, 0.3, HEIGHT - 0.0002 + 0.0145 + 0.0498]
        gear.place(m, d, d.qpos[:-7])
        human = gear.human_force(m, d, 0.0005)
        self.assertGreater(human[2], 0.0)
        self.assertGreater(gear.reactions[0, 2], 0.0)
        np.testing.assert_allclose(human, d.qfrc_constraint[:3], atol=1e-9)
        np.testing.assert_allclose(gear.force, d.qfrc_constraint[-6:-3], atol=1e-9)
        mj.mj_step(m, d)
        gear.after(m, d, 0.0005)
