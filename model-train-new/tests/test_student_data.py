"""Prevent replacement of the cumulative data or import of failed/held-out rows."""

import hashlib
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from motionlab.data.student_data import (
    accumulated_folders,
    audit,
    check_index,
    check_states,
    ledger,
    require_history,
    source_map,
)
from motionlab.data.visits import selected


def metadata(index, count=None):
    rows = index["conditions"][:count]
    return dict(
        conditions=[r["case"] for r in rows],
        condition_count=len(rows),
        donor=rows[0]["sha256"],
        labels=[{"key": r["case"], "source": r["sha256"]} for r in rows[1:]],
        **{k: index[k] for k in ("period", "goal", "mujoco", "block")},
    )


class SupervisionTests(unittest.TestCase):
    def test_cumulative_sources(self):
        index = ledger()
        meta = metadata(index)
        self.assertGreaterEqual(require_history(meta), 102)
        self.assertEqual(
            require_history(meta, previous=metadata(index, 68)),
            len(index["conditions"]),
        )
        for change in ("last", "old", "donor", "order", "task", "duplicate"):
            bad = deepcopy(meta)
            if change == "last":
                bad = metadata(index, -1)
            if change == "old":
                bad["labels"][50]["source"] = "e" * 64
            if change == "donor":
                bad["donor"] = "f" * 64
            if change == "order":
                bad["labels"].reverse()
            if change == "task":
                bad["period"] -= 1
            if change == "duplicate":
                bad["conditions"][-1] = bad["conditions"][0]
            with self.subTest(change=change), self.assertRaises(ValueError):
                require_history(bad)
        old = deepcopy(meta)
        old["labels"][5]["source"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "predecessor"):
            require_history(meta, previous=old)

    def test_paths_and_restore(self):
        index = ledger()
        base = metadata(index, 16)
        with TemporaryDirectory() as td:
            root = Path(td)
            with self.assertRaises(FileNotFoundError):
                accumulated_folders(base, root, [])
            expected = []
            for row in index["conditions"][16:]:
                folder = root / row["folder"]
                folder.mkdir(parents=True)
                (folder / "admission.json").touch()
                expected.append(folder)
            self.assertEqual(accumulated_folders(base, root, []), expected)
            with self.assertRaises(ValueError):
                accumulated_folders(base, root, [expected[0], expected[0]])
            with self.assertRaises(ValueError):
                accumulated_folders(base, root, [root / base["conditions"][0]])
        index["conditions"][1]["folder"] = "../invalid"
        with self.assertRaises(ValueError):
            check_index(index)

    def test_provenance(self):
        index = ledger()
        index["conditions"] = index["conditions"][:2]
        index["feedback"] = []
        donor, row = index["conditions"]
        with TemporaryDirectory() as td:
            root = Path(td)
            folder = root / row["folder"]
            folder.mkdir(parents=True)
            (root / "donor.pt").write_bytes(b"fixture")
            donor["sha256"] = hashlib.sha256(b"fixture").hexdigest()
            tape = np.full((461, 354), 0.1)
            states = np.ones((462, 3))
            row["sha256"] = hashlib.sha256(tape.tobytes()).hexdigest()
            row["states"] = hashlib.sha256(states.tobytes()).hexdigest()
            row.pop("interior", None)
            row.pop("visits", None)
            row["source_model"] = "2" * 64
            np.savez(folder / "serial.npz", states=states, u=tape)
            np.savez(folder / "search.npz", u=tape)
            admission = {
                "case": row["case"],
                "admitted": True,
                "success": 1,
                "source_type": "verified_student",
                "uninterrupted_ticks": 461,
                "source_model": row["source_model"],
            }
            (folder / "admission.json").write_text(json.dumps(admission))
            (folder / "subject.json").write_text(
                json.dumps({"key": row["case"], "width": 230, "shape": [1, 1, 1]})
            )
            meta = metadata(index)
            self.assertEqual(audit(root, root, meta, index)["count"], 2)
            with self.assertRaises(ValueError):
                check_states(index, row["case"], states * 2)
            admission["uninterrupted_ticks"] = 460
            (folder / "admission.json").write_text(json.dumps(admission))
            with self.assertRaisesRegex(ValueError, "lineage"):
                audit(root, root, meta, index)
            np.savez(folder / "search.npz", u=tape * 2)
            with self.assertRaisesRegex(ValueError, "muscle tape"):
                audit(root, root, meta, index)
            meta["condition_count"] += 1
            with self.assertRaises(ValueError):
                source_map(meta)

    def test_nominate_verified_training_only(self):
        row = {
            "case": "nominal",
            "success": "1",
            "feedback": "1",
            "sigma": "0",
            "noise_seed": "0",
            "policy": "a",
        }
        rows = [
            row,
            dict(row, case="held"),
            dict(row, case="prior"),
            dict(row, case="fall", success="0"),
            dict(row, case="noise", sigma="0.001"),
            dict(row, case="open", feedback="0"),
            dict(row, policy="b"),
        ]
        self.assertEqual(
            selected(rows, {r["case"] for r in rows} - {"held"}, {"prior"}),
            {"nominal": "a"},
        )
