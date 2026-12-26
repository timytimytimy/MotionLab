"""Synthetic regression tests. No KIT files, GPU or upstream install needed."""
import csv
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import w0_check as w0


class Checks(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        override = patch.object(w0, "BASE", self.root)
        override.start()
        self.addCleanup(override.stop)
        for split, n in (("train", 972), ("test", 108)):
            lines = [f"KIT/{i % 3}/{split}{i}.npz" for i in range(n)]
            (self.root / f"kit_kinesis_{split}.txt").write_text("\n".join(lines))
        self.log = self.root / "log"
        self.npz = self.root / "out.npz"

    def test_split(self):
        report = w0.manifest_report()
        self.assertEqual((report["clips"], report["shared_subject_dirs"]), (1080, 3))
        p = self.root / "kit_kinesis_test.txt"
        p.write_text(p.read_text().replace("test0.", "train0."))
        with self.assertRaisesRegex(ValueError, "overlap"):
            w0.indices()

    def rollout(self):
        names = [f"{i % 3}/test{i}" for i in range(108)]
        starts = np.arange(108) * 4
        return dict(names=names, fps=100, qpos=np.zeros((3, 108, 89)),
                    act=np.zeros((3, 108, 354)), alive=np.ones((3, 108), bool),
                    clip_start=starts, clip_len=np.full(108, 4),
                    f=starts + np.arange(3)[:, None], ref_qpos=np.zeros((432, 89)))

    def test_timeline(self):
        data = self.rollout()
        data["alive"][2, 0] = False
        data["f"][2, 0] = 0  # The restarted clip is no longer being evaluated.
        np.savez(self.npz, **data)
        self.log.write_text(json.dumps(dict(norm_return=0.9, n_failed=0, failed=[])))
        with self.assertRaisesRegex(ValueError, "duration"):
            w0.evaluate(self.log, self.npz)
        self.log.write_text(json.dumps(dict(norm_return=0.9, n_failed=1, failed=["0/test0"])))
        self.assertEqual(w0.evaluate(self.log, self.npz)["n_failed"], 1)
        data["f"][1, 1] += 1
        np.savez(self.npz, **data)
        with self.assertRaisesRegex(ValueError, "reference frames"):
            w0.evaluate(self.log, self.npz)
        data["clip_start"][2] += 1
        np.savez(self.npz, **data)
        with self.assertRaisesRegex(ValueError, "reference layout"):
            w0.evaluate(self.log, self.npz)

    def test_eval(self):
        data = self.rollout()
        names = data["names"]
        res = dict(norm_return=0.903, n_failed=0, failed=[])
        self.log.write_text("upstream log\n" + json.dumps(res))
        np.savez(self.npz, **data)
        self.assertEqual(w0.evaluate(self.log, self.npz)["clips"], 108)
        for bad in [dict(names=names[::-1]), dict(fps=50), dict(act=np.zeros((3, 108, 353))),
                    dict(qpos=np.zeros((3,108,7))), dict(act=np.full((3,108,354),1.5)),
                    dict(alive=np.repeat([[True], [False], [True]], 108, axis=1))]:
            with self.subTest(key=list(bad)), self.assertRaises(ValueError):
                np.savez(self.npz, **(data | bad))
                w0.evaluate(self.log, self.npz)
        np.savez(self.npz, **data)
        for bad in (dict(n_failed=1), dict(norm_return=0.4)):
            self.log.write_text(json.dumps(res | bad))
            with self.assertRaises(ValueError):
                w0.evaluate(self.log, self.npz)

    def test_warmup_loss(self):
        rows = ["iteration,nonfinite,wm_loss,pi_gradnorm,pi_loss,v_loss,sim_rew,imag_rew"]
        for i in range(50, 601, 50):
            rows.append(f"{i},0,1,1,1,1,1,1")
        self.log.write_text("\n".join(rows).replace("50,0,1,", "50,0,nan,", 1))
        with self.assertRaisesRegex(ValueError, "nonfinite wm_loss"):
            w0.smoke(self.log)

    def test_smoke(self):
        keys = "iteration nonfinite wm_loss pi_loss v_loss pi_gradnorm sim_rew imag_rew".split()
        for grad, n, valid in [(1, 600, True), (0, 600, False), ("nan", 600, False), (1, 550, False)]:
            with self.log.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(keys)
                for i in range(50, n + 1, 50):
                    writer.writerow([i, 0, 1, -1, 1, grad, 1, 1])
            if valid:
                self.assertTrue(w0.smoke(self.log)["actor_gradient"])
            else:
                with self.assertRaises(ValueError):
                    w0.smoke(self.log)

    def test_upstream_must_run_target(self):
        tests = ["test_sim_matches_analytic_heads", "test_runner_learns_and_round_trips",
                 *(f"test_{i}" for i in range(8))]
        root = w0.ET.Element("testsuite")
        for name in tests:
            w0.ET.SubElement(root, "testcase", classname="tests.test_env", name=f"{name}[{w0.TASK}]")
        other = w0.ET.SubElement(root, "testcase", classname="tests.test_env", name="test_opt[MS]")
        w0.ET.SubElement(other, "skipped")
        w0.ET.ElementTree(root).write(self.log)
        self.assertEqual(w0.upstream_tests(self.log), dict(passed=10, skipped=1, myofullbody=10))
        w0.ET.SubElement(root[0], "skipped")
        w0.ET.ElementTree(root).write(self.log)
        with self.assertRaisesRegex(ValueError, "skipped"):
            w0.upstream_tests(self.log)

    def test_reload_requires_complete_finite_rollout_but_not_pretrained_score(self):
        data = self.rollout()
        res = dict(norm_return=0.3, n_failed=108, failed=data["names"])
        self.log.write_text(json.dumps(res))
        np.savez(self.npz, **data)
        with self.assertRaisesRegex(ValueError, "band"):
            w0.evaluate(self.log, self.npz)
        self.assertEqual(w0.reload_policy(self.log, self.npz)["n_failed"], 108)
        self.log.write_text(json.dumps(res | dict(norm_return=float("nan"))))
        with self.assertRaises(ValueError):
            w0.reload_policy(self.log, self.npz)
        self.log.write_text(json.dumps(res))
        data["act"][2, 2, 2] = float("nan")
        np.savez(self.npz, **data)
        with self.assertRaises(ValueError):
            w0.reload_policy(self.log, self.npz)

    def test_inventory_binds_path_and_bytes(self):
        import w0_intake as intake
        a, b = self.root.resolve() / "a", self.root.resolve() / "b"
        a.write_bytes(b"left")
        b.write_bytes(b"right")
        with patch.object(intake, "BASE", self.root):
            digest = intake.inventory_digest([a, b])
            self.assertEqual(digest, intake.inventory_digest([b, a]))
            a.write_bytes(b"right")
            b.write_bytes(b"left")
            self.assertNotEqual(digest, intake.inventory_digest([a, b]))
            b.write_bytes(b"changed")
            self.assertNotEqual(digest, intake.inventory_digest([a, b]))
