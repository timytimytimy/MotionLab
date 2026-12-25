import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@unittest.skipUnless(
    all(
        importlib.util.find_spec(k)
        for k in ("mujoco", "musclemimic_models", "scipy", "opensim", "clarabel")
    ),
    "body dependencies",
)
class Development(unittest.TestCase):
    def setUp(self):
        from d0_ground import Retarget

        self.rig = Retarget()
        self.p = np.repeat(self.rig.neutral[None], 2000, axis=0)
        t = np.arange(2000)
        self.p[:, :, 0, 2] -= sum(
            0.20 * np.exp(-(((t - x) / 100) ** 2)) for x in (350, 1000, 1650)
        )[:, None]

    def test_bad_inputs(self):
        from d0_ground import qc, split

        qc(self.p)
        bad = self.p.copy()
        bad[1000] = np.nan
        for p in (bad, self.p[:, ::-1], self.p * 1000):
            with self.assertRaises(ValueError):
                qc(p)
        bounds = list(split(self.p))
        self.assertEqual([x[1] for x in bounds], [350, 1000, 1650])
        self.assertTrue(all(b[0] > a[2] for a, b in zip(bounds, bounds[1:])))

    def test_frame(self):
        from d0_ground import qc

        basis = qc(self.p)
        np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-10)
        self.assertGreater(np.linalg.det(basis), 0)

        def mirror(p):
            return p[:, ::-1] * [1, -1, 1]

        np.testing.assert_array_equal(mirror(mirror(self.p)), self.p)

    @unittest.skipUnless(os.environ.get("D0_GROUND"), "optional calibration files")
    def test_dev(self):
        from d0_ground import SOURCES, qc, read, split

        for n in SOURCES:
            p = Path(os.environ["D0_GROUND"]) / n.rsplit("_squat_", 1)[0] / (n + ".c3d")
            pts, force, _, labels = read(p)
            self.assertEqual(len(force), len(pts))
            self.assertEqual(len(set(labels)), 16)
            a = list(split(pts))
            self.assertEqual(len(a), 3)
            for x in a:
                bad = pts.copy()
                bad[x[1]] = np.nan
                with self.assertRaises(ValueError):
                    qc(bad)


@unittest.skipUnless(os.environ.get("W0_WEIGHTS"), "optional public checkpoint")
class Weights(unittest.TestCase):
    def test_strict_reload(self):
        from w0_weights import verify

        result = verify(Path(os.environ["W0_WEIGHTS"]))
        self.assertTrue(result["reload_exact"])
        self.assertEqual(result["parameters"]["pi"], 10629506)
        self.assertFalse(result["kit_evaluated"])

    def test_expand(self):
        from w0_expand import probe

        result = probe(Path(os.environ["W0_WEIGHTS"]))
        self.assertEqual(result["output_untrained"], 62)
        self.assertEqual(result["row_mismatch"], 112)
        self.assertLessEqual(result["max_abs_random"], 1e-5)
