import os
import unittest
from pathlib import Path

from body_cpu import fixture
from knee_stops import compare, pair, source_stops


@unittest.skipUnless(os.getenv("MECHANICS_DIR"), "donors")
class KneeStops(unittest.TestCase):
    def test_isolation(self):
        a, b = pair(Path(os.environ["MECHANICS_DIR"]))
        rows = list(compare(a, b, [-1, 0, 46, 62, 90, 121]))
        self.assertEqual(len([r for r in rows if r["retained"]]), 4)
        self.assertTrue(
            all(r["master"] == 0 for r in rows if 0 <= r["angle_deg"] <= 120)
        )
        for angle, label in [
            (46, "knee_angle_rotation2_r"),
            (62, "knee_angle_beta_translation2_r"),
        ]:
            (row,) = [
                r for r in rows if r["angle_deg"] == angle and r["joint"] == label
            ]
            self.assertGreater(row["reaction"], 0)
            self.assertEqual(row["retained"], 0)

    def test_missing_coupler(self):
        s = fixture()
        (eq,) = [e for e in s.equalities if e.name1 == "knee_angle_rotation2_r"]
        eq.active = False
        with self.assertRaises(ValueError):
            source_stops(s, Path(os.environ["MECHANICS_DIR"]))
