import csv, json, tempfile, unittest
from pathlib import Path
from body_evidence import grid, DIMENSIONS, FIELDS, check, digest


class TestEvidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = t = Path(tmp.name)
        (t / "trials").mkdir()
        trial = t / "trials/example"
        trial.write_text("synthetic only")
        body = "a" * 64
        m = t / "manifest.json"
        m.write_text(
            json.dumps(
                dict(
                    body_hash=body,
                    scene="test",
                    toolchain="test",
                    solver="test",
                    licenses="test",
                    rebuild="test",
                )
            )
        )
        checks = [
            dict(
                **dict(zip(DIMENSIONS, cell)),
                muscle="test",
                axis="test",
                metric="test",
                op="<=",
                limit="1",
                unit="mm",
            )
            for cell in sorted(grid())
        ]
        self.p = dict(
            body_hash=body,
            manifest_sha256=digest(m),
            initial_states=["test"],
            perturbations=["test"],
            calibration=["one"],
            holdout=["two"],
            light_kg=5,
            checks=checks,
        )
        self.rows = [
            dict(
                **r,
                body_hash=body,
                required="1",
                value="0",
                status="通过",
                evidence="trials/example",
                sha256=digest(trial),
                reason="",
            )
            for r in checks
        ]

    def runcheck(self):
        p = self.root / "protocol.json"
        p.write_text(json.dumps(self.p))
        with (self.root / "coverage.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(self.rows)
        return check(self.root, digest(p))

    def test_pass_never_authorizes(self):
        self.assertEqual(len(self.rows), 4500)
        x = self.runcheck()
        self.assertTrue(x["reviewable"])
        self.assertFalse(x["training_authorized"])
        self.rows[0].update(status="代理", reason="synthetic")
        self.assertFalse(self.runcheck()["reviewable"])

    def test_missing(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.runcheck()
        self.p["checks"].pop()
        with self.assertRaisesRegex(ValueError, "scope"):
            self.runcheck()

    def test_invalid(self):
        for key, value in [
            ("required", "0"),
            ("limit", "9"),
            ("value", "NaN"),
            ("value", "2"),
            ("sha256", ""),
            ("evidence", "../example"),
        ]:
            old = self.rows[0][key]
            self.rows[0][key] = value
            with self.assertRaises(ValueError):
                self.runcheck()
            self.rows[0][key] = old

    def test_leakage(self):
        self.p["holdout"] = ["one"]
        with self.assertRaisesRegex(ValueError, "leakage"):
            self.runcheck()
