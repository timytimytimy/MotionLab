import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
READY = all(
    importlib.util.find_spec(m)
    for m in ["clarabel", "mujoco", "musclemimic_models", "scipy", "opensim"]
)
if READY:
    import mujoco as mj
    from active_stance import active_legs
    from active_transfer import ablate
    from body_cpu import project
    from knee_frames import candidate, compare
    from mechanics import build, check
    from paired_mechanics import alias, paired
    from path_ablation import scan


@unittest.skipUnless(READY, "install requirements-abdomen.txt")
class Mechanics(unittest.TestCase):
    def test_virtual_work(self):
        rows = list(check(build(False), 2))
        self.assertEqual(len(rows), 416)
        for key in ["force_err", "velocity_err", "torque_err", "fd_err"]:
            self.assertLess(max(v[key] for v in rows), 1e-6)

    def test_crosswalk(self):
        self.assertEqual(alias("FDP2_left"), "FDPI")
        self.assertEqual(alias("MF_m1t.1_r"), "MF_m1t_1_r")
        self.assertEqual(alias("EDC5"), "EDCL")


@unittest.skipUnless(READY and os.getenv("MECHANICS_DIR"), "need pinned donor set")
class Sources(unittest.TestCase):
    def setUp(self):
        self.folder = Path(os.environ["MECHANICS_DIR"])
        self.raj = self.folder / "raj.osim"

    def test_child_frames(self):
        rows = list(compare(self.raj))
        self.assertEqual(len(rows), 50)
        self.assertLess(max(r["translation_mm"][1] for r in rows), 0.001)
        self.assertGreater(max(r["translation_mm"][0] for r in rows), 15)
        self.assertLess(max(abs(r["path_mm"]["bflh"][1]) for r in rows), 0.001)

    def test_direct_and_factorized(self):
        m = candidate(self.raj)
        r = list(ablate(self.raj, paired(m, self.folder, "leg")))
        self.assertEqual(len(r), 1200)
        pairs = [abs(v[3] - v[4]) for v in r if v[3] is not None]
        self.assertGreater(len(pairs), 1000)
        self.assertLess(max(pairs), 1e-6)

    def test_gain_restore(self):
        m = candidate(self.raj)
        types = m.actuator_gaintype.copy()
        d = mj.MjData(m)
        d.act[:] = 1
        project(m, d)
        initial = d.actuator_force.copy()
        with active_legs(m, self.raj):
            project(m, d)
            self.assertEqual(np.count_nonzero(m.actuator_gaintype != types), 80)
            self.assertGreater(np.max(abs(initial - d.actuator_force)), 100)
        self.assertIsNone(mj.get_mjcb_act_gain())
        np.testing.assert_array_equal(m.actuator_gaintype, types)
        project(m, d)
        np.testing.assert_allclose(d.actuator_force, initial)

    def test_moving_path(self):
        m = build(False)
        rows = list(scan(m, self.folder, "arm"))
        self.assertGreater(abs(rows[0]["R"][0] - rows[0]["R"][1]), 0.03)
        self.assertLess(max(abs(v["R"][0] - v["R"][3]) for v in rows), 1e-5)
        for group, size in [("torso", 164), ("arm", 100)]:
            data = list(paired(m, self.folder, group))
            self.assertEqual(len(data), 5 * size)
            self.assertEqual(len(set(x["name"] for x in data)), size)
