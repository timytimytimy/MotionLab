"""A reference is never an action source or an environment reset."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from web_imitation import (
    JOINTS,
    Reference,
    fingerprint,
    flexion_metrics,
    similarity,
    weights,
)


class WebImitationTest(unittest.TestCase):
    def test_identical_and_moving_away(self):
        q = np.zeros(len(JOINTS))
        self.assertAlmostEqual(similarity(q, q, 100, q, q, 100), 1)
        for pose, speed, depth in [(q + 0.1, q, 100), (q, q + 0.1, 100), (q, q, 120)]:
            self.assertLess(similarity(pose, speed, depth, q, q, 100), 1)

    def test_supported_fall_does_not_imply_flexion(self):
        ids = ("hip_flexion_r", "hip_flexion_l", "knee_angle_r", "knee_angle_l")
        model = SimpleNamespace(joint=lambda k: SimpleNamespace(qposadr=[ids.index(k)]))
        q = np.deg2rad([[22, 22, 11, 11], [-28, -28, 0, 0], [-30, -30, 4, 4]])
        r = flexion_metrics(model, q, [145, 170], [True, False])
        self.assertEqual(r["knee_gain_deg"], 0)
        self.assertEqual(r["knee_at_peak_deg"], 0)
        self.assertAlmostEqual(r["hip_at_peak_deg"], -28)
        self.assertIsNone(
            flexion_metrics(model, q, [145, 170], [False, False])["hip_at_peak_deg"]
        )

    def test_fade(self):
        np.testing.assert_allclose(
            [weights(i, 4, "web") for i in range(4)], [1, 2 / 3, 1 / 3, 0]
        )
        self.assertEqual([weights(i, 4, "task") for i in range(4)], [0] * 4)

    @patch("web_imitation.check_model")
    def test_kinematics_only(self, check):
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "clip.json"
            clip.write_text("body 1")
            file = Path(tmp) / "ik.npz"

            def joint(k):
                return SimpleNamespace(
                    qposadr=[JOINTS.index(k)], dofadr=[JOINTS.index(k)]
                )

            q = np.zeros(len(JOINTS))
            e = SimpleNamespace(
                m=SimpleNamespace(joint=joint), fk=SimpleNamespace(qpos=q, qvel=q)
            )
            data = {
                "target_stance": "520-30",
                "goal_mm": 400,
                "clip_sha256": fingerprint(clip),
                "dt": 0.01,
                "provenance": "synthetic-web-ik",
                "bar_kg": 0,
                "reset_allowed": False,
                "qpos": np.zeros((3, len(q))),
                "qvel": np.zeros((3, len(q))),
                "com": np.array([[0, 0, 0.9], [0, 0, 0.5], [0, 0, 0.9]]),
            }
            np.savez(file, **data)
            ref = Reference(file, e, "520-30", 400, clip)
            check.assert_called_once()
            self.assertAlmostEqual(ref.score(e, 1, 400), 1)
            self.assertAlmostEqual(ref.score(e, 100, 0), 1)
            np.testing.assert_array_equal(q, np.zeros_like(q))
            for key, value in [
                ("goal_mm", 140),
                ("target_stance", "400-30"),
                ("clip_sha256", "bad"),
                ("bar_kg", 20),
                ("reset_allowed", True),
                ("com", np.zeros((3, 3))),
            ]:
                np.savez(file, **{**data, key: value})
                with self.assertRaises(ValueError):
                    Reference(file, e, "520-30", 400, clip)
