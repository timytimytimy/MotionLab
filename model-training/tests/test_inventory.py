"""Offline checks on the published source inventory, independent of MuJoCo."""
import csv
from pathlib import Path
import unittest


class InventoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (Path(__file__).resolve().parents[1] / "handbook/body-inventory.csv").open(
            encoding="utf-8", newline=""
        ) as src:
            cls.rows = list(csv.DictReader(src))
        cls.j = {r["name"]: r for r in cls.rows if r["kind"] == "joint"}
        cls.a = {r["name"]: r for r in cls.rows if r["kind"] == "actuator"}

    def test_inventory(self):
        self.assertEqual((len(self.rows), len(self.j), len(self.a)), (539, 123, 416))
        for group, count in ((self.j, 83), (self.a, 354)):
            self.assertEqual({r["W0"] for r in group.values()}, {"kept", "removed"})
            self.assertEqual(sum(r["W0"] == "kept" for r in group.values()), count)
        for r in self.a.values():
            self.assertTrue(r["dependency_or_tendon"] and r["body_or_path"])

    def test_dependencies(self):
        for r in self.j.values():
            dep = r["dependency_or_tendon"]
            if dep not in {"independent", "locked", "free_root"}:
                self.assertEqual(self.j[dep]["W0"], "kept")
        self.assertEqual(sum(r["dependency_or_tendon"] == "independent" and
                             r["W0"] == "kept" for r in self.j.values()), 31)
        for side in ("r", "l"):
            self.assertEqual(self.j["flexion_" + side]["dependency_or_tendon"], "independent")
            for prefix in ("acromioclavicular_r1_", "sternoclavicular_r2_"):
                self.assertEqual(self.j[prefix + side]["dependency_or_tendon"], "shoulder_elv_" + side)
            self.assertEqual(self.j["knee_angle_rotation3_" + side]["dependency_or_tendon"],
                             "knee_angle_" + side)

    def test_hand_and_back(self):
        for suffix, side in (("", "r"), ("_left", "l")):
            finger = self.a["FDP2" + suffix]
            self.assertEqual(finger["W0"], "removed")
            self.assertIn("lunate_" + side, finger["body_or_path"])
            self.assertEqual(self.a["LAT1" + suffix]["W0"], "kept")
            self.assertIn("scapula_" + side, self.a["LAT1" + suffix]["body_or_path"])
