import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from lifters_corpus import TEST, TRAIN, admit, validate_pair
from lifters_data import events
from lifters_design import design
from lifters_direct import goal_response
from lifters_recovery import restore, snapshot


class TestData(unittest.TestCase):
    def test_goal_probe_is_offline_and_clipped(self):
        class Policy:
            def encode(self, x):
                return x[:, -1:] - 0.145

            def __call__(self, x):
                return SimpleNamespace(mean=x[:, -1:].expand(-1, 438)), None

        x = torch.zeros(2, 2692, dtype=torch.double)
        x[:, -1] = x.new_tensor([0.14, 0.996])
        before = x.clone()
        response = goal_response(Policy(), x, 10)
        torch.testing.assert_close(x, before)
        np.testing.assert_allclose(response["rms"], [0.01, 0.004])
        self.assertEqual(response["sign_changes"], [1, 0])
        with self.assertRaises(ValueError):
            goal_response(Policy(), x, 0)

    def test_design(self):
        rows = list(design(80, 27))
        self.assertEqual(rows, list(design(80, 27)))
        stances = [f"{r['mm']}-{r['toe']}" for r in rows]
        self.assertFalse(set(stances) & set(TEST))
        self.assertEqual({k: stances.count(k) for k in TRAIN}, dict.fromkeys(TRAIN, 20))
        self.assertEqual(len({r["arms"] for r in rows}), 3)
        for key in ["torso", "femur", "tibia", "hip"]:
            self.assertGreater(len({r["profile"][key] for r in rows}), 60)
        self.assertGreater(max(r["goal"] for r in rows), 400)
        self.assertLess(min(r["goal"] for r in rows), 120)
        self.assertTrue(all(r["down"] + r["hold"] + r["up"] <= 250 for r in rows))

    def test_same_state(self):
        w = SimpleNamespace(b=SimpleNamespace(state=["q", "v", "act", "warm", "push"]))
        for obj, keys in (
            (w.b, w.b.state),
            (w, ["prev", "bottom", "lock", "count", "done"]),
        ):
            for k in keys:
                setattr(obj, k, torch.ones(1))
        origin = snapshot(w)
        for _ in range(2):
            w.b.warm.zero_()
            w.lock.zero_()
            w.prev.zero_()
            w.b.push.zero_()
            restore(w, origin)
            self.assertTrue(all(t.item() == 1 for t in snapshot(w)))

    def test_pair(self):
        failed = np.zeros((30, 10))
        failed[:, 9] = 1
        failed[-1, 7] = 1
        passed = np.zeros((65, 10))
        passed[:, 9] = 1
        passed[-1, [5, 8]] = [50, 1]
        r = {
            "start": 120,
            "stop": 125,
            "baseline": "fall",
            "score": [1, 1, 50, -0.1],
            "anchor": [0, 1, 40, -0.2],
        }
        validate_pair(r, failed, passed)
        for index, value in ((7, 0), (8, 1), (9, 0)):
            a = failed.copy()
            a[-1, index] = value
            with self.assertRaises(ValueError):
                validate_pair(r, a, passed)
        for index, value in ((7, 1), (8, 0), (9, 0), (5, 49)):
            a = passed.copy()
            a[-1, index] = value
            with self.assertRaises(ValueError):
                validate_pair(r, failed, a)
        with self.assertRaises(ValueError):
            validate_pair(dict(r, baseline="timeout"), failed, passed)

    @patch("lifters_corpus.model_id", return_value="test")
    def test_reject_unpaired_or_heldout(self, _):
        d = {
            "u": np.zeros((2, 438)),
            "x": np.zeros((2, 2692)),
            "knee_model": "test",
            "names": np.arange(438),
            "reason": "recovered",
            "contact": "mesh-normal-v2",
            "goal_mm": 80,
            "stance": "520-30",
            "depth": np.array([80, 0]),
            "qpos": np.zeros((3, 136)),
            "lock": 50,
        }
        admit(d, d["names"])
        for change in [
            {"stance": "280-30"},
            {"hip_spacing_pct": 105},
            {"lock": 49},
            {"depth": np.array([78, 0])},
            {"reason": "fall"},
            {"metadata": json.dumps({}), "metrics": []},
        ]:
            with self.assertRaises(ValueError):
                admit(dict(d, **change), d["names"])

    def test_event_timing(self):
        offsets = events(np.r_[np.arange(100), np.arange(100, 0, -1), np.zeros(50)])
        self.assertLess(offsets["early"], offsets["late"])
        self.assertLess(offsets["late"], 100)
        self.assertGreater(offsets["front"], 100)
