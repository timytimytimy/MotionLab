from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from motionlab.experiments.workspace import workdir
from motionlab.infra.storage import InsufficientSpace


class Workspace(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name).resolve() / "experiment"
        self.other = self.run.parent / "archive"
        self.other.write_bytes(b"unique")
        self.opts = dict(reserve=10, limit=300000, peak=4096)

    def record(self, run, step, **kw):
        data = dict(
            step=step, rng=torch.get_rng_state(), state=torch.arange(400), optimizer={}
        )
        return run.snapshot(
            step,
            data,
            bound=32000,
            validate=lambda r: self.assertEqual(r["step"], step),
            **kw,
        )

    def test_rotation_restart_and_no_scan(self):
        with workdir(self.run, **self.opts) as s:
            (self.run / "other.pt").write_bytes(b"other")
            s.arrays("labels.npz", ok=np.ones(5, bool), x=np.ones((5, 4)))
            for i in range(5):
                self.record(s, i, best=i == 1)
            self.assertEqual([i["step"] for i in s.index["saved"]], [1, 3, 4])
            self.assertEqual(len(list(self.run.glob("resume*"))), 3)
            self.assertTrue(s.index["removed"] > 0)
            with self.assertRaises(BlockingIOError):
                with workdir(self.run, resume=True, **self.opts):
                    pass
        with workdir(self.run, resume=True, **self.opts) as s:
            state = torch.load(s.latest(), weights_only=True)
            self.assertEqual(state["step"], 4)
            self.record(s, 5, best=True)
            self.assertEqual([e["step"] for e in s.index["saved"]], [4, 5])
            self.assertTrue((self.run / "other.pt").exists())
            self.assertTrue((self.run / "labels.npz").exists())
        self.assertEqual(self.other.read_bytes(), b"unique")

    def test_reject_before_low_space_and_during_oversize(self):
        with workdir(self.run, **self.opts) as s:
            self.record(s, 0)
            with patch("motionlab.infra.storage.shutil.disk_usage") as space:
                space.return_value.free = 50
                with self.assertRaises(InsufficientSpace):
                    self.record(s, 1)
            with self.assertRaises(InsufficientSpace):
                s.disk.publish("extra", 4, lambda f: f.write(b"12345"))
            with self.assertRaises(InsufficientSpace):
                s.disk.check(300000)
            with self.assertRaises(ValueError):
                s.snapshot(
                    2,
                    {},
                    bound=10000,
                    validate=lambda r: (_ for _ in ()).throw(ValueError()),
                )
            self.assertEqual(torch.load(s.latest(), weights_only=True)["step"], 0)
            self.assertFalse(list(self.run.glob(".write-*")))
            self.assertEqual(len(list(self.run.glob("resume*"))), 1)

    def test_changed_or_pinned_generation_stops_deletion(self):
        with workdir(self.run, **self.opts) as s:
            self.record(s, 1)
            p = s.latest()
            self.record(s, 2)
            (self.run / ".keep").touch()
            with self.assertRaises(ValueError):
                self.record(s, 3)
            (self.run / ".keep").unlink()
            p.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                self.record(s, 3)
            self.assertEqual(p.read_bytes(), b"changed")
        with self.assertRaises(ValueError):
            with workdir(self.run, resume=True, **self.opts):
                pass

    def test_refuse_symlink_and_traversal(self):
        with workdir(self.run, **self.opts) as s:
            with self.assertRaises(ValueError):
                s.json("../archive", dict())
            (self.run / "fake.pt").symlink_to(self.other)
            with self.assertRaises(ValueError):
                s.json("fake.pt", dict(), replace=True)
            with self.assertRaises(ValueError):
                s.disk.check(0)
        self.assertEqual(self.other.read_bytes(), b"unique")
