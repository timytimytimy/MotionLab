"""Small regression tests for real pinned assets; optional dependency for offline docs CI."""

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
READY = all(
    importlib.util.find_spec(p) for p in ("mujoco", "musclemimic_models", "scipy")
)
if READY:
    import mujoco as mj
    from body_cpu import compile_body, independent, project
    from standing_cpu import controller, fit, trial


@unittest.skipUnless(READY, "install requirements-body.txt for physics tests")
class BodyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = compile_body()
        cls.base = compile_body(False)

    def test_structure(self):
        base, full = self.base, self.full
        self.assertEqual((len(independent(base)), len(independent(full))), (31, 71))
        self.assertAlmostEqual(base.body_mass.sum(), full.body_mass.sum(), places=8)
        before = [base.actuator(i).name for i in range(base.nu)]
        after = [full.actuator(i).name for i in range(full.nu)]
        self.assertEqual(len(set(after) - set(before)), 62)
        self.assertIn("FDP2", set(after) - set(before))
        self.assertEqual([n for n in after if n in before], before)

    def test_constraints(self):
        m = self.full
        d = mj.MjData(m)
        d.joint("knee_angle_r").qpos[0] = 1.1
        d.joint("shoulder_elv_l").qpos[0] = 0.6
        basis = project(m, d)
        self.assertEqual(d.ne, m.neq)
        np.testing.assert_allclose(d.efc_pos[: m.neq], 0, atol=1e-10)
        v = basis @ np.linspace(-0.4, 0.5, basis.shape[1])
        out = np.empty(d.nefc)
        mj.mj_mulJacVec(m, d, out, v)
        np.testing.assert_allclose(out[: m.neq], 0, atol=1e-10)

    def test_no_fixture_support(self):
        m = self.full
        d, res = fit(m)
        self.assertLess(np.max(abs(res)), 0.01)
        p = controller(m, d)
        u = p(d)
        self.assertTrue(np.all((0 <= u) & (u <= 1)))
        self.assertFalse(d.xfrc_applied.any() or d.qfrc_applied.any())
        q = d.qpos.copy()
        record, _ = trial(m, d, p, 0.1)
        self.assertEqual(record["result"], "held")
        np.testing.assert_array_equal(q, d.qpos)
        d.qpos[2] += 0.2
        record, _ = trial(m, d, None, 0.1)
        self.assertEqual(record["result"], "foot_lost")
