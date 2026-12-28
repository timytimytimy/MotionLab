"""Inputs to the single-body experiment must not leak tests or muscle commands."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from motionlab.data.cohort import training, labels
from motionlab.body.anatomy import key
from motionlab.body.subjects import Shape, build
from motionlab.data.student_data import ledger
from motionlab.tasks.squat_progress import MotionScore
from .inventory import sampling_weights
from .supplement import TARGETS, TEMPO


class Index(unittest.TestCase):
    def test_makeup_conditions_are_new_training_cells(self):
        originals = {r["case"] for r in ledger()["conditions"]}
        proposed = {key(w, Shape(*s)) for w, s in TARGETS + TEMPO}
        self.assertEqual(len(proposed), len(TARGETS) + len(TEMPO))
        self.assertTrue(
            proposed.issubset(set(labels(training(originals, 512))) - originals)
        )

    def test_body_and_width_draws_cover_rare_cells(self):
        names = [r["case"] for r in ledger()["conditions"]]
        weights = sampling_weights(names)
        self.assertEqual(set(weights), set(names))
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        self.assertGreater(min(weights.values()), 0.0)
        self.assertLess(
            sum(v for k, v in weights.items() if k.split("-")[0] in ["270", "350"]),
            57 / 102,
        )
        with self.assertRaises(ValueError):
            sampling_weights(names + names[:1])


REFERENCE = Path(__file__).resolve().parents[4] / "runs/family/return350/serial.npz"


@unittest.skipUnless(REFERENCE.is_file(), "requires the verified private reference")
class StatesOnly(unittest.TestCase):
    def test_scoring_never_needs_demonstration_excitations(self):
        m = build()
        with np.load(REFERENCE, allow_pickle=False) as src:
            fields = {name: src[name] for name in ("states", "metrics", "loads")}
        x = fields["states"][0]
        a = MotionScore(m, REFERENCE, "350-1-1-1", x)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "body.npz"
            np.savez(path, **fields)
            b = MotionScore(m, path, "350-1-1-1", x)
            for u, v in zip(a.tables, b.tables, strict=True):
                np.testing.assert_array_equal(u, v)
            with self.assertRaises(ValueError):
                MotionScore(m, path, "270-1-1-1", x)
            np.savez(path, **{**fields, "loads": np.zeros_like(fields["loads"])})
            with self.assertRaises(ValueError):
                MotionScore(m, path, "350-1-1-1", x)
            fields["states"][-1, 0] += 0.001
            np.savez(path, **fields)
            with self.assertRaises(ValueError):
                MotionScore(m, path, "350-1-1-1", x)
