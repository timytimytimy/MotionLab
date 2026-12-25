import os
import unittest
from pathlib import Path

import numpy as np
from joint_source import model
from wrap_isolate import isolate
from wrap_screen import compare, inventory
from wrap_work import worst


@unittest.skipUnless(os.getenv("MECHANICS_DIR"), "donors")
class Checks(unittest.TestCase):
    folder = Path(os.environ.get("MECHANICS_DIR", "donors"))

    def test_inventory(self):
        m = model(self.folder)
        ids, _, idx, *_ = inventory(m)
        self.assertEqual(len(set(idx)), 262)
        self.assertEqual(len(set(ids)), 176)
        self.assertEqual(np.count_nonzero(m.wrap_prm[idx] >= 0), 246)

    def test_controls(self):
        rows = [r for k, r in compare(self.folder, 8) if k == "tendons"]
        self.assertEqual(len(rows), 416)
        for r in rows:
            if not r["n"]:
                self.assertEqual(r["max_mm"], 0)

    def test_witness(self):
        rows = list(worst(self.folder, free=True))
        events = list(isolate(self.folder, rows))
        self.assertEqual(len({r["name"] for r in events}), 30)
        silent = {r["name"] for r in events if r["count_same"]}
        self.assertEqual(len(silent), 20)
        self.assertIn("BIClong", silent)
        selected = [r["name"] for r in events if abs(r["free_mm"]) < 0.001]
        self.assertEqual(len(set(selected)), 23)
        self.assertEqual(len(selected), 23)
        for r in events:
            if r["name"] not in selected:
                self.assertLess(r["before_mm"] * r["after_mm"], 0)
