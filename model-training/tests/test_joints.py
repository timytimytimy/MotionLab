import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
folder = Path(os.environ.get("MECHANICS_DIR", "."))
ready = (
    all(
        importlib.util.find_spec(k)
        for k in ("mujoco", "opensim", "musclemimic_models", "scipy", "clarabel")
    )
    and (folder / "ch9.osim").exists()
)


@unittest.skipUnless(ready, "CPU donor bundle")
class JointTests(unittest.TestCase):
    def test_components(self):
        from joint_audit import Polynomial, intervals

        self.assertEqual(
            intervals([-2, 2], [(Polynomial([0, 0, 1]), [1, 5])]), [[-2, -1], [1, 2]]
        )

    @unittest.skipUnless(os.environ.get("MYOSIM_MODELS"), "MyoArm XML")
    def test_inventory(self):
        from joint_audit import inventory

        rows = list(inventory(folder, Path(os.environ["MYOSIM_MODELS"])))
        self.assertEqual(len(rows), 126)
        self.assertEqual(sum(r["master"] is not None for r in rows), 51)
        self.assertEqual(sum("mirror" in r for r in rows), 104)
        for r in rows:
            self.assertLess(max(r.get("mirror", [0])), 1e-8)
            self.assertLess(max(r["internal"]), 1e-5)
            if r["projected"]:
                self.assertLess(r["projected"][0], 1e-5)
            if r["name"] in ("knee_angle_l", "knee_angle_r"):
                self.assertEqual(len(r["feasible"]), 4)

    def check_pair(self, g, angle):
        from exact_joints import joint_test

        rows = list(joint_test(folder, g))
        for side in "rl":
            fixed = [r for r in rows if r["side"] == side and r["mode"] == "exact"]
            self.assertLess(max(r["torque_Nm"] for r in fixed), 1e-5)
            self.assertLess(max(max(r["error"]) for r in fixed), 3e-4)
            self.assertGreater(
                max(
                    r["error"][1]
                    for r in rows
                    if r["side"] == side and r["mode"] == "host"
                ),
                angle,
            )

    def test_wrist(self):
        self.check_pair("arm", 40)

    def test_tibia_sign(self):
        self.check_pair("tibia", 0.0003)

    def test_patella(self):
        self.check_pair("leg", 0.8)

    def test_double_count(self):
        from joint_source import paired

        rows = list(paired(folder, "leg"))
        self.assertGreater(
            min(r["err"][0] for r in rows if r["body"] == "patella_offset_only"), 2.7
        )

    @unittest.skipUnless(os.environ.get("DN_PROBE"), "source headers")
    def test_tendon_isolation(self):
        from fiber_reference import compare

        rows = list(compare(folder, os.environ["DN_PROBE"]))
        self.assertEqual(len(rows), 1440)

        def errors(mode):
            return {
                r["name"]
                for r in rows
                if r["ms"] == 1000
                and r["mode"] == mode
                and abs(r["model_N"] - r["ref_N"]) > 1.0e-4
            }

        self.assertFalse(errors("donor_slack_and_standard_tendon"))
        self.assertEqual(
            {
                r["name"]
                for r in rows
                if r["ms"] == 1000
                and r["mode"] == "donor_slack"
                and abs(r["model_N"] - r["ref_N"]) > 1
            },
            {n + "_" + s for n in ("soleus", "gasmed", "gaslat") for s in "rl"},
        )

    def test_source_application(self):
        import mujoco as mj
        from exact_joints import Exact
        from source_reach import SourceReach

        e = Exact(folder)
        a = SourceReach(folder)
        d = mj.MjData(a.m)
        r = mj.MjData(e.m)
        q = {"deviation_r": 0.12, "flexion_l": -0.2, "knee_angle_l": 0.87}
        e.forward(r, q)
        for k, v in q.items():
            d.joint(k).qpos[0] = v
        a.apply(d)
        for n in e.curves:
            np.testing.assert_allclose(d.joint(n).qpos, r.joint(n).qpos)
        self.assertAlmostEqual(a.domain["shoulder_rot"][1], np.pi / 9, places=7)
