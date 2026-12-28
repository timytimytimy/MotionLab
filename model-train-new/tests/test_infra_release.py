"""Isolated AutoDL project recovery. Never mounts or publishes to remote storage."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

import torch

from motionlab.artifacts import sha
from motionlab.experiments.checkpoints import phase_inputs, read_resume
from native_eval import publish as publish_panel

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "cloud" / "autodl"
SPEC = importlib.util.spec_from_file_location("autodl_publish", SCRIPTS / "publish.py")
PUBLISH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PUBLISH)


class Release(unittest.TestCase):
    def test_verified_phase_release_and_isolated_entry(self):
        with tempfile.TemporaryDirectory() as td, chdir(td):
            shutil.copytree(
                ROOT / "src", "src", ignore=shutil.ignore_patterns("__pycache__")
            )
            student, ckpt = Path("student.pt"), Path("resume.pt")
            geometry, cert = Path("geometric-only.csv"), Path("certificates.csv")
            student.write_bytes(b"student")
            geometry.write_text("geometry")
            cert.write_text("original")
            common = {
                "cohort": "example",
                "period": 461,
                "goal": 400,
                "block": 4,
                "mujoco": "3.16.0",
            }
            cfg = dict(
                **common,
                relative=False,
                student=sha(student),
                cases=["c1"],
                objective={"arm": "full", "certificates": sha(cert)},
                geometry_sha256=sha(geometry),
            )
            torch.save(
                {
                    "architecture": "muscle-ppo-v1",
                    "relative": False,
                    "update": 8,
                    "settings": cfg,
                    "optimizer": {},
                    "rng": torch.tensor([0]),
                    "error_rng": torch.tensor([1]),
                    "state": {},
                    "meta": dict(
                        **common, source=sha(student), update=8, rl_conditions=["c1"]
                    ),
                },
                ckpt,
            )
            archive = Path("release.tar.gz")
            Path("blind.csv").write_text("never deploy")
            cert.write_text("stale")
            with self.assertRaisesRegex(ValueError, "phase input"):
                PUBLISH.bundle(archive, SCRIPTS, ckpt, student)
            self.assertFalse(archive.exists())
            cert.write_text("original")
            PUBLISH.bundle(archive, SCRIPTS, ckpt, student)
            with tarfile.open(archive) as f:
                self.assertNotIn("blind.csv", f.getnames())
                self.assertEqual(len(f.getnames()), len(set(f.getnames())))
                f.extractall("restored", filter="data")
            with chdir("restored"):
                recovered = read_resume(ckpt)
                self.assertEqual(recovered["settings"], cfg)
                self.assertEqual(len(phase_inputs(cfg, geometry, cert)), 2)
                for src in (
                    "native_eval.c",
                    "native_batch.c",
                    "warp_factor.cu",
                    "motionlab/infra/tree.cu",
                    "motionlab/experiments/benchmark.py",
                ):
                    self.assertTrue((Path("src") / src).is_file())
                env = os.environ.copy()
                paths = [str(Path("src").resolve())]
                paths.extend(
                    p
                    for p in env.get("PYTHONPATH", "").split(os.pathsep)
                    if p and Path(p).resolve() != ROOT / "src"
                )
                env["PYTHONPATH"] = os.pathsep.join(paths)
                help_text = subprocess.check_output(
                    [sys.executable, "-B", "src/train.py", "train", "--help"],
                    env=env,
                    text=True,
                )
                self.assertIn("--no-fast-physics", help_text)
            Path("src/motionlab/infra/tree.cu").unlink()
            with self.assertRaisesRegex(ValueError, "tree.cu"):
                PUBLISH.bundle(Path("bad.tar.gz"), SCRIPTS, ckpt, student)

    def test_receipt_matches_csv_and_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "panel.csv"
            publish_panel(out, [{"case": "a"}], receipt={"checks": []})
            receipt = out.with_suffix(".csv.run.json")
            self.assertEqual(json.loads(receipt.read_text())["csv_sha256"], sha(out))
            old = receipt.read_bytes()
            with self.assertRaises(FileExistsError):
                publish_panel(out, [{"case": "b"}], receipt={"checks": [1]})
            self.assertEqual(old, receipt.read_bytes())
            self.assertEqual(out.read_text(), "case\na\n")
