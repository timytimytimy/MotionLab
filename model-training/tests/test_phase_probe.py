import copy
import json
import unittest
from pathlib import Path

import numpy as np
from dip_evaluate import RecoveryPulse, TorsoPulse
from dip_train import TEST, conditions, paired_onsets
from phase_audit import gae
from phase_probe import CASES
from phase_response import compare
from phase_review import validate


class Sampling(unittest.TestCase):
    def test_measure_policy_and_allocator_separately(self):
        base = {
            k: np.zeros((n, m))
            for k, n, m in (
                ("states", 51, 9),
                ("obs", 51, 1154),
                ("actions", 50, 4),
                ("metrics", 50, 4),
            )
        }
        trial = copy.deepcopy(base)
        trial["obs"][26, 709] = 0.3
        trial["obs"][26, 271] = 0.1
        trial["metrics"][24, 2] = 11
        trial["actions"][32, 0] = 0.5
        trial["states"][32, 1] = 1
        output = compare(base, trial, 200)
        self.assertEqual(output["same_phase_action_rms"], 0.0)
        self.assertEqual(output["dv_mm_s"], 11)
        self.assertEqual(output["next_excitation_max"], 0.3)
        self.assertEqual(output["next_activation_max"], 0.1)
        trial["actions"][25, 2] = 2.0
        output = compare(base, trial, 200)
        self.assertEqual(output["request_delta"][2], 2.0)
        self.assertEqual(output["clipped_delta"][2], 1.0)
        trial["obs"][20, 0] = 1.0
        with self.assertRaises(AssertionError):
            compare(base, trial, 200)

    def test_pairing(self):
        for seed in [0, 7, 93]:
            rng = np.random.default_rng(seed)
            for block in range(3):
                group = []
                for i in range(4):
                    j = block * 4 + i
                    original = conditions(rng, j)
                    paired = paired_onsets(original, seed, j)
                    self.assertEqual(paired, paired_onsets(original, seed, j))
                    self.assertEqual(original[:2], paired[:2])
                    self.assertEqual([x for x, _ in original], [x for x, _ in paired])
                    self.assertNotEqual(paired[2][1], paired[4][1])
                    for a, b in (paired[2:4], paired[4:]):
                        self.assertEqual(a, (-b[0], b[1]))
                    group.append(paired)
                for k in range(2, 6):
                    self.assertEqual(
                        sorted(r[k][1] for r in group), [140, 260, 340, 450]
                    )

    def test_diagnostic_separation(self):
        with self.assertRaises(ValueError):
            TorsoPulse(-20, 700)
        with self.assertRaises(ValueError):
            RecoveryPulse(20, 860)
        for f, t in CASES:
            self.assertNotIn(t, {x for _, x in TEST})
            self.assertGreaterEqual(1500 - t - 50, 600)
            RecoveryPulse(f, t)

    def test_advantage(self):
        np.testing.assert_allclose(gae([1, 2], [0.1, 0.2], 4, 0.5, 0.8), [2.52, 3.8])
        np.testing.assert_allclose(gae([1, 2], [0.1, 0.2], 0, 0.5, 0.8), [1.72, 1.8])


class Public(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "handbook/cpu-v153/phase-0.5-7.json"
            ).read_text()
        )

    def test_result(self):
        result = validate(self.data)
        self.assertGreater(result["steps"], 0)
        self.assertGreater(result["success_failure_invalid"]["back"][2], 0)
        self.assertGreater(result["success_failure_invalid"]["forward"][1], 0)

    def test_exclusion(self):
        x = copy.deepcopy(self.data)
        x["buffer"]["records"][5]["index"] = 5
        with self.assertRaisesRegex(ValueError, "exclusion"):
            validate(x)

    def test_premature_push(self):
        x = copy.deepcopy(self.data)
        x["rows"][2]["trace"][68][2] += 0.01
        with self.assertRaisesRegex(ValueError, "prefix"):
            validate(x)

    def test_frozen(self):
        x = copy.deepcopy(self.data)
        x["buffer"]["updates"] = 1
        with self.assertRaisesRegex(ValueError, "frozen"):
            validate(x)

    def test_stable(self):
        x = copy.deepcopy(self.data)
        x["rows"][0]["trace"][-1][4] = 0
        with self.assertRaisesRegex(ValueError, "success"):
            validate(x)
