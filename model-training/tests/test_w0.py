"""Synthetic regression tests. No KIT files, GPU or upstream install needed."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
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
        return dict(names=names, fps=100, qpos=np.zeros((3, 108, 7)),
                    act=np.zeros((3, 108, 354)), alive=np.ones((3, 108), bool),
                    clip_start=starts, clip_len=np.full(108, 4),
                    f=starts + np.arange(3)[:, None], ref_qpos=np.zeros((432, 7)))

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
