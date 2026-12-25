import csv
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from intrinsic_map import audit, donor


class Integrity(unittest.TestCase):
    def test_corrupt(self):
        with TemporaryDirectory() as tmp:
            for name in ("ms-hand", "ms-tendon", "ms-muscle"):
                (Path(tmp) / (name + ".xml")).write_text("<mujoco/>")
            with self.assertRaises(ValueError):
                donor(Path(tmp))


@unittest.skipUnless(
    (Path(os.getenv("MECHANICS_DIR", "donors")) / "ms-muscle.xml").exists(),
    "needs MS-Human and DN files",
)
class Intrinsic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp:
            audit(Path(os.getenv("MECHANICS_DIR", "donors")), Path(tmp))
            cls.data = {}
            for path in Path(tmp).glob("*.csv"):
                with path.open() as f:
                    cls.data[path.stem] = list(csv.DictReader(f))

    def test_proxy(self):
        self.assertEqual(len(self.data["intrinsic"]), 13)
        for row in self.data["intrinsic"]:
            self.assertEqual(row["dn_N"], row["proxy_N"])
        self.assertEqual(len(self.data["override"]), 16)
        self.assertLess(
            max(abs(float(r["residual_mm"])) for r in self.data["override"]), 3e-6
        )
        rows = self.data["arms"]
        self.assertEqual(len(rows), 260)
        self.assertEqual(
            sum(
                r["joint"].startswith("pm")
                and float(r["host_mm"]) < 0
                and float(r["peak_proxy_mm"]) == 0
                for r in rows
            ),
            8,
        )

    def test_derivative(self):
        self.assertEqual(len(self.data["fd"]), 10)
        for r in self.data["fd"]:
            for key in ("host_mm", "shifted_mm", "proxy_mm"):
                self.assertLess(float(r[key]), 5e-6)

    def test_isolate(self):
        heads = {(r["head"], r["joint"]): r for r in self.data["heads"]}
        for joint in ("cmc_flexion", "cmc_abduction"):
            a = heads["1stDI_MC1", joint]
            self.assertGreater(float(a["peak_delta_mm"]), 0.3)
            self.assertLess(float(a["shifted_delta_mm"]), 1e-10)
            self.assertEqual(float(heads["1stDI_MC2", joint]["peak_host_Nm"]), 0)
        a = heads["1stDI_MC1", "mcp2_abduction"]
        self.assertGreater(float(a["shifted_delta_mm"]), 4)
        self.assertEqual(a["peak_delta_mm"], a["shifted_delta_mm"])
