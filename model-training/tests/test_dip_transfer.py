import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from balance_review import load
from dip_intent import leg_request, trunk_change
from dip_push import scheduled
from dip_transfer import reconstruct
from transfer_review import check, review

BOOK = Path(__file__).resolve().parents[1] / "handbook"


class Transfer(unittest.TestCase):
    def test_impulse(self):
        for n in (200, 400):
            self.assertEqual(
                [i for i in range(4 * n) if scheduled(i, 0.1 / n)],
                list(range(2 * n, 3 * n)),
            )
        with self.assertRaises(ValueError):
            scheduled(0, 0.003)

    def test_request(self):
        e = SimpleNamespace(
            goal=0.12, bottom=False, z0=1.0, com=[0, 0, 0.89], vcom=[0, 0, -0.4]
        )
        self.assertEqual(leg_request(e, True), 0)
        self.assertEqual(leg_request(e, False), 1)
        e.vcom[-1] = 0.4
        self.assertEqual(leg_request(e, True), 1)
        e.bottom = True
        self.assertEqual(leg_request(e, False), 0)

    def test_forward_from_feet(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "demo.csv"
            with p.open("w") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        n + "_" + a + "_m"
                        for n in (
                            "l_foot_heel",
                            "r_foot_heel",
                            "l_foot_toe",
                            "r_foot_toe",
                            "trunk_c7",
                            "trunk_t12",
                            "com",
                        )
                        for a in "xyz"
                    ]
                )
                for d, y in [(0, 0), (0.2, -1), (0.1, 1)]:
                    w.writerow(
                        [0] * 6 + [0, -1, 0] * 2 + [0, y, 1, 0, 0, 0, 0, 0, 1 - d]
                    )
            self.assertAlmostEqual(trunk_change(p, 0.1), np.pi / 8)
            with self.assertRaises(ValueError):
                trunk_change(p, 0.3)

    def test_unique_candidate(self):
        data = json.loads((BOOK / "dip-policy.json").read_text())
        prior = {"w": np.array([-0.8, -0.03])}
        self.assertEqual(reconstruct(data, prior).shape, (4, 2))
        for r in data["search"]:
            r["score"] = None
        with self.assertRaises(ValueError):
            reconstruct(data, prior)

    def test_recheck(self):
        review(BOOK / "cpu-v149")

    def test_bad_inputs(self):
        for name, col, i in (
            ("push-1", 25, 20),
            ("push-1", 3, 50),
            ("push--1", 0, 10),
            ("warm-dip", 8, 130),
            ("warm-shallow", 7, 0),
        ):
            k = name + "-0.5"
            d = load(BOOK / "cpu-v149", k)
            d["trace"][i][col] += 1
            with self.assertRaises(ValueError):
                check(k, d)
        k = "markers-intent-0.25"
        d = load(BOOK / "cpu-v149", k)
        d["success"] = True
        with self.assertRaises(ValueError):
            check(k, d)
