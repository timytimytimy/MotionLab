"""The comparison is two arms with identical environments, not three studies."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from motionlab.experiments.tracking import arguments, settings

from .paired import ARMS
from .run import REFERENCES


class MatchedSettings(TestCase):
    def test_same_inputs_and_task_on_fresh_run_and_resume(self):
        p = argparse.ArgumentParser()
        arguments(p)
        self.assertEqual(set(ARMS), {"A", "BC"})
        presets = {}
        with TemporaryDirectory() as directory:
            for arm, flags in ARMS.items():
                base = [REFERENCES, directory, "--updates", "20"]
                opts = p.parse_args([REFERENCES, directory, *flags])
                opts = vars(settings(opts))
                presets[arm] = opts
                (Path(directory) / "config.json").write_text(
                    json.dumps({"options": opts})
                )
                restored = settings(p.parse_args([*base, "--resume"]))
                self.assertEqual(vars(restored), opts)

        a, b = presets["A"], presets["BC"]
        different = {
            k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k]
        }
        self.assertEqual(
            different,
            {
                "expert",
                "microbatch",
                "epochs",
                "lr",
                "metal_attention",
                "lattice_center",
                "lattice_share",
                "sigma",
                "max_kl",
                "value_lr",
                "clip_epsilon",
                "gamma",
                "gae_lambda",
                "policy_grad_clip",
                "chunk_size",
                "initial_log_std",
            },
        )
        self.assertEqual((a["epochs"], b["epochs"]), (2, 10))
        self.assertEqual(
            (a["seed"], a["control_ms"], a["decisions_per_batch"]), (7, 40, 2048)
        )
        self.assertTrue(a["goal"] and a["match"])
        self.assertFalse(a["adaptive"])
