"""Local checks without model training. The two-episode integration is opt-in."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from . import kinesis_runtime as runtime


class Runtime(unittest.TestCase):
    def test_unknown_sources_and_training_arrays_rejected(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            with self.assertRaises(FileNotFoundError):
                runtime.bundle(root)
            f = root / "other.npz"
            np.savez(f, motion_id=[0], time_s=[0.0], qpos=np.zeros((1, 53)))
            with self.assertRaisesRegex(ValueError, "training|train pose cache"):
                runtime.pose_data(f)

    def test_marker_uses_offset_within_same_motion_only(self):
        lib = runtime.CacheFK.__new__(runtime.CacheFK)
        lib.t = np.array([0.0, 0.2])
        lib.motion_id = 1
        lib.q = np.zeros((2, 53))
        lib.q[:, 3] = 1
        lib.vel = np.zeros((2, 52))
        lib.x = np.zeros((2, 24, 3))
        lib.x[1, 0, 0] = 0.6
        lib.rot = np.zeros((2, 24, 4))
        lib.dx = np.full_like(lib.x, 3.0)
        lib.initial_rot = runtime.Rotation.identity()
        ref = lib.get_motion_state_intervaled([1], [1 / 30], np.zeros((1, 3)))
        self.assertAlmostEqual(ref["xpos"][0, 0, 0], 0.1)
        self.assertAlmostEqual(ref["body_vel"][0, 0, 0], 3.0)
        with self.assertRaises(ValueError):
            lib.get_motion_state_intervaled([2], [0.1])

    def test_limit_readout_keeps_knees_and_coupled_slides_separate(self):
        model = SimpleNamespace(
            jnt_qposadr=np.array([0, 1, 2]),
            jnt_limited=np.ones(3),
            jnt_range=np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 0.005]]),
        )
        d = SimpleNamespace(qpos=np.array([0.2, 0.3, -0.0004]))
        groups = ([0], [0, 1], [0, 1], [2])
        snap = d.qpos.copy()
        out = runtime.margins(model, d, groups)
        np.testing.assert_array_equal(d.qpos, snap)
        self.assertTrue(out["beyond"])
        self.assertAlmostEqual(out["slide_mm"], -0.4)
        self.assertGreater(out["knee_deg"], 0.0)
        d.qpos[0] = np.deg2rad(-0.003)
        out = runtime.margins(model, d, groups)
        self.assertAlmostEqual(out["knee_deg"], -0.003)
        self.assertAlmostEqual(out["independent_deg"], -0.003)

    @unittest.skipUnless(
        os.environ.get("KINESIS_SOURCE"),
        "Set KINESIS_SOURCE to the pinned upstream checkout",
    )
    @torch.no_grad()
    def test_pair_from_official_env_no_control_overwrite(self):
        api = runtime.upstream(os.environ["KINESIS_SOURCE"])
        data = runtime.pose_data(
            Path(
                os.environ.get(
                    "KINESIS_POSES", runtime.ROOT / "upstream/legs_back_train.npz"
                )
            )
        )
        e = runtime.environment(api, data, 0)
        self.addCleanup(e.close)
        with torch.random.fork_rng(devices=[]):
            a = runtime.setup_policy(api, e, 7)
            self.assertEqual((e.mj_model.nu, e.mj_model.na), (290, 290))
            self.assertEqual(e.control_freq_inv, 5)
            self.assertAlmostEqual(e.dt, 1 / 30)
            first, trace, old, _ = runtime.episode(api, e, a, 0, 0, 7, 0, False)
            again, trace2, new, _ = runtime.episode(api, e, a, 0, 0, 7, 0, True)
        self.assertTrue(first["end_terminated"])
        self.assertEqual(first["initial_nonzero"], 0)
        self.assertGreater(again["initial_nonzero"], 0)
        for item in ("act", "ctrl", "time"):
            self.assertTrue(again[item + "_unchanged"])
        self.assertEqual(again["initial_act"], first["end_act"])
        self.assertEqual(again["initial_ctrl"], first["end_ctrl"])
        self.assertEqual(again["initial_time"], trace[-1]["physical_time_s"])
        np.testing.assert_array_equal(np.delete(new - old, runtime.TOUCH), 0)
        self.assertTrue(all(r["mapping_error"] < 1e-6 for r in trace + trace2))
        self.assertTrue(all(0 < r["reward"] <= 1 for r in trace + trace2))
        self.assertFalse(a.policy_net.training)
        self.assertEqual(a.policy_net.norm.n.item(), 0)
