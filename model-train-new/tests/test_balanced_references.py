"""Protect per-split depth allocation and the 2 ms screening contract."""

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from motionlab.data.balanced import GRADES, balanced
from motionlab.data.clip_store import SCHEMA, catalogue, check_inverse, load_record
from motionlab.data.reference_plan import band, partition
from motionlab.experiments import reference_library as library
from motionlab.infra.storage import Budget

CFG = json.loads((library.ROOT / "configs/squat-library.json").read_text())


def synthetic(case):
    arrays = dict(
        qpos=np.array([case["slot"], 1, 2]),
        inverse_ticks=np.arange(3),
        inverse_residuals=np.zeros((3, 3)),
        inverse_foot_N=np.ones((3, 2)),
    )
    row = dict(
        inverse_complete=True,
        inverse_samples=3,
        inverse_bad_ticks=0,
        force_residual_N=0.0,
        moment_residual_Nm=0.0,
        joint_residual_Nm=0.0,
        min_estimated_foot_N=1.0,
        achieved=case["measured_grade"],
    )
    return row, arrays


class Balanced(unittest.TestCase):
    def test_slots_only_no_simulation(self):
        goals = Counter()
        identities = defaultdict(list)
        cells = {}
        for i in range(800):
            a = balanced(CFG, i, 0)
            who = tuple(a["shape"])
            split = a["split"]
            goals[split, a["measured_grade"]] += 1
            identities[who].append((split, a["measured_grade"]))
            for trial in (a, balanced(CFG, i, 2)):
                self.assertEqual(trial["shape"], a["shape"])
                self.assertEqual(trial["measured_grade"], a["measured_grade"])
                self.assertEqual(partition(CFG, trial["width"], trial["toe"]), split)
                self.assertEqual(
                    cells.setdefault(band(trial["width"], trial["toe"]), split), split
                )
                self.assertFalse(trial.get("fallback"))
        for split, per_grade in (("train", 96), ("development", 32), ("test", 32)):
            for grade in GRADES:
                self.assertEqual(goals[split, grade], per_grade)
        self.assertEqual(len(identities), 400)
        for pair in identities.values():
            self.assertEqual(len(pair), 2)
            self.assertEqual(pair[0][0], pair[1][0])
            self.assertNotEqual(pair[0][1], pair[1][1])

    def test_dense_array_coverage(self):
        row, a = synthetic(balanced(CFG, 0, 0))
        check_inverse(row, a)
        for bad in (
            dict(inverse_ticks=[0, 0, 2]),
            dict(inverse_ticks=[0, 2]),
            dict(inverse_residuals=np.ones((3, 3))),
            dict(inverse_foot_N=np.full((3, 2), np.nan)),
        ):
            with self.assertRaises(ValueError):
                check_inverse(row, dict(a, **bad))

    def test_missing_grade_cannot_publish_and_resume_is_idempotent(self):
        p = argparse.ArgumentParser()
        library.arguments(p)

        def fit(job):
            c = job[0]
            row, arrays = synthetic(c)
            bad = c["slot"] == 4 and c["attempt"] == 0
            if bad:
                row["achieved"] = "below"
            return dict(
                schema=SCHEMA,
                case=c,
                metrics=row,
                worker_s=1.0,
                reasons=["different measured grade"] if bad else [],
            ), None if bad else arrays

        self.enterContext(patch.object(library, "fit", side_effect=fit))
        self.enterContext(
            patch.object(
                library,
                "identity",
                side_effect=lambda _, plan: dict(plan=plan, inverse_check="all-2ms"),
            )
        )
        self.enterContext(patch.object(library, "source", return_value=None))
        self.enterContext(
            patch.object(
                library,
                "Budget",
                side_effect=lambda *a, **k: Budget(*a, reserve=1, **k),
            )
        )
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp).resolve() / "sample"
            args = [str(root), "--count", "5", "--workers", "1"]
            self.assertEqual(
                library.generate(
                    p.parse_args([*args, "--balanced", "--attempts", "1"])
                ),
                2,
            )
            file = root / "catalogue.json"
            first = json.loads(file.read_text())
            self.assertEqual(first["pending"], [4])
            self.assertEqual(
                first["quotas"]["train"]["contact"], dict(target=1, accepted=0)
            )
            with self.assertRaisesRegex(ValueError, "completed"):
                catalogue(root)
            self.assertEqual(
                library.generate(p.parse_args([*args, "--resume", "--attempts", "2"])),
                0,
            )
            b = file.read_bytes()
            for row in catalogue(root):
                load_record(root, row)
            self.assertEqual(library.generate(p.parse_args([*args, "--resume"])), 0)
            self.assertEqual(file.read_bytes(), b)
            before = json.loads(b)
            before["records"][4]["metrics"]["achieved"] = "below"
            file.write_text(json.dumps(before))
            with self.assertRaisesRegex(ValueError, "depth"):
                catalogue(root)

    def test_invalid_mode(self):
        p = argparse.ArgumentParser()
        library.arguments(p)
        for extra in (["--count", "6"], ["--depth-tries", "97"]):
            with self.assertRaisesRegex(ValueError, "Balanced"):
                library.generate(p.parse_args(["ignored", "--balanced", *extra]))
