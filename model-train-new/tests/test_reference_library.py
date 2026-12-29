import json
from collections import deque
from pathlib import Path
import tempfile
import unittest
import numpy as np

from motionlab.data.clip_store import SCHEMA, load_record, recover, save_trial, validate
from motionlab.data.reference_plan import band, partition, proposal
from motionlab.infra.storage import Budget, InsufficientSpace
from motionlab.infra.workers import bounded_map

PLAN = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/squat-library.json").read_text()
)


class Cumulative(unittest.TestCase):
    def test_no_repartition_or_neighbor_leak(self):
        poses = {}
        feet = {}
        for slot in range(1002):
            c = proposal(PLAN, slot, 0)
            for a in (0, 2):
                r = proposal(PLAN, slot, a)
                self.assertEqual(c["shape"], r["shape"])
                split = partition(PLAN, r["width"], r["toe"])
                self.assertEqual(split, r["split"])
                self.assertEqual(poses.setdefault(tuple(r["shape"]), split), split)
                self.assertEqual(
                    feet.setdefault(band(r["width"], r["toe"]), split), split
                )
                self.assertEqual(sum(r["clock_cs"]) % 4, 0)
        self.assertEqual(len(poses), 334)
        self.assertEqual(proposal(PLAN, 1, 1), proposal(PLAN, 1, 1))

    def test_resume_failed_then_success_and_detect_data_change(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            store = Budget(root, reserve=1)
            record = dict(
                schema=SCHEMA, reasons=["crosses bound"], case=proposal(PLAN, 2, 0)
            )
            save_trial(store, record, None)
            good, failed, counters = recover(root, PLAN)
            self.assertEqual((len(good), len(failed), counters[2]), (0, 1, 1))
            record.update(reasons=[], case=proposal(PLAN, 2, 1))
            x = np.arange(4)
            row = save_trial(store, record, dict(qpos=x))
            np.testing.assert_array_equal(load_record(root, row)["qpos"], x)
            recovered, _, counts = recover(root, PLAN)
            self.assertEqual(recovered, [row])
            self.assertEqual(counts[2], 2)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                validate([row, row])
            with self.assertRaisesRegex(ValueError, "overlap"):
                validate(
                    [row, dict(row, case={**row["case"], "split": "test", "slot": 20})]
                )
            with self.assertRaises(FileExistsError):
                save_trial(store, record, dict(qpos=x))
            (root / row["file"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "bytes changed"):
                load_record(root, row)

    def test_limit_and_dynamic_queue(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            full = Budget(root, reserve=1, limit=300)
            with self.assertRaises(InsufficientSpace):
                save_trial(
                    full,
                    dict(schema=SCHEMA, reasons=[], case=proposal(PLAN, 0, 0)),
                    dict(qpos=np.arange(2)),
                )
            self.assertFalse(list(root.glob("trial-*")))
        queue = deque([-3])
        out = bounded_map(abs, queue, 1)
        self.assertEqual(next(out), 3)
        queue.append(-2)
        self.assertEqual(list(out), [2])
