"""Tests for the student, its paired training set and unassisted evaluation."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from motionlab.body.physics import mj, model
from motionlab.experiments.settings import ROOT as PROJECT_ROOT
from motionlab.experiments.studies._shared.demonstration import excitation_noise, judge
from motionlab.experiments.studies._shared.environment import PERIOD
from motionlab.experiments.studies._shared.feedback import Feedback, load_net
from motionlab.experiments.studies.feedback.demonstrations import (
    lateral_pushes,
    student_windows,
)
from motionlab.experiments.studies.feedback.feedback_eval import verify
from motionlab.experiments.studies.feedback.imitate import load_examples, valid_labels

ROOT = PROJECT_ROOT / "runs" / "distill"


class FeedbackTests(unittest.TestCase):
    def test_random_stream_per_episode_and_clean_anchor(self):
        for fn in (excitation_noise, lateral_pushes, student_windows):
            x = fn([0, 1, 17], 2 * PERIOD, 719)
            self.assertFalse(x[:, 0].any())
            self.assertTrue(x[:, 2].any())
            np.testing.assert_array_equal(x[:, 2:], fn([17], 2 * PERIOD, 719))
            self.assertFalse(np.array_equal(x[:, 2:], fn([17], 2 * PERIOD, 720)))
        self.assertEqual(lateral_pushes([1], PERIOD, 1).shape, (PERIOD, 1, 2))

    def test_whole_episode_split_and_masked_actions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            accepted = [[i, j] for i in range(4) for j in range(2) if (i, j) != (1, 1)]
            for i, j in accepted:
                x = np.full((PERIOD, 531), i, dtype=np.float32)
                u = np.zeros((PERIOD, 354), dtype=np.float32)
                if i:
                    u[:5] = np.nan
                np.savez(root / f"{i}-{j}.npz", x=x, contact=x[:, :2], u=u)
            meta = {
                "cycles": 2,
                "goal": 120,
                "mujoco": mj.__version__,
                "accepted": accepted,
                "episodes": 3,
            }
            (root / "manifest.json").write_text(json.dumps(meta))
            (x, u), (vx, vu) = load_examples(root, cutoff=2)
            self.assertEqual(x[:, 0, 0].tolist(), [0, 0, 2, 2])
            self.assertEqual(vx[:, 0, 0].tolist(), [3, 3])
            self.assertEqual(valid_labels(u).sum(), 4 * PERIOD - 10)
            self.assertEqual(valid_labels(vu, clean=False).sum(), 2 * PERIOD - 10)
            u[2, 0, 1] = 0
            with self.assertRaises(ValueError):
                valid_labels(u)
            with self.assertRaises(ValueError):
                load_examples(root, cutoff=3)

    def test_unsupported_substep_invalidates_following_repetitions(self):
        t = 2 * PERIOD
        r = {
            "metrics": np.zeros((t, 2, 4)),
            "loads": np.ones((t, 2, 5, 3)),
            "joints": np.zeros((t, 2, 6)),
        }
        r["loads"][..., 2] = 0
        for offset in (0, PERIOD):
            r["metrics"][offset + 100, :, 2] = 122
            r["joints"][offset + 100, :, 1::3] = 30
        r["loads"][5, 1, 3, 1] = 0
        self.assertEqual(judge(r, 120).tolist(), [[True, True], [False, False]])

    def test_inference_uses_only_sensor_vector(self):
        obs = torch.randn(3, 533)
        for mode in ("abs", "delta"):
            net = Feedback(torch.randn(354, 31), mode)
            net.init(obs, torch.rand(3, 354))
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "snapshot.pt"
                torch.save({"state": net.state_dict(), "dim": 192, "mode": mode}, path)
                loaded = load_net(path)
                self.assertEqual(loaded(obs).shape, (3, 354))
                torch.testing.assert_close(loaded(obs), net(obs), atol=0, rtol=0)
                torch.testing.assert_close(loaded(obs)[1], loaded(obs[1]))

    @unittest.skipUnless(
        (ROOT / "verified/student.pt").is_file()
        and (ROOT / "no-push/initial.npy").is_file(),
        "local rollout fixtures unavailable",
    )
    def test_real_student_matches_the_uninterrupted_recording(self):
        if mj.__version__ != "3.16.0":
            self.skipTest("local fixture requires MuJoCo 3.16.0")
        torch.set_num_threads(1)
        initial = np.load(ROOT / "no-push/initial.npy", allow_pickle=False)
        with tempfile.TemporaryDirectory() as tmp:
            _, info = verify(model(), initial, ROOT / "verified/student.pt", Path(tmp))
            self.assertEqual(info["continuous_passes"], 3)
            with (
                np.load(Path(tmp) / "continuous.npz") as replay,
                np.load(ROOT / "verified/continuous.npz") as ref,
            ):
                for k in ref.files:
                    np.testing.assert_array_equal(replay[k], ref[k])
