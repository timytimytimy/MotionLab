"""Study 77. Paired cohorts, branch identity and causal privilege boundaries."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from motionlab.data.artifacts import sha
from motionlab.training.sequences import imitation
from .direct_correct import courses, verified
from .direct_fit import subset
from .direct_rl import prior_metrics
from .sequence_cases import prospective, WIDTHS, YAW
from .transfer_batch import balanced


class Study77(unittest.TestCase):
    def test_holdout(self):
        other = {s for s, _ in balanced()}
        rows = prospective()
        self.assertEqual(len({s for s, _ in rows} - other), 16)
        self.assertEqual(len(rows) * len(WIDTHS) * len(YAW), 96)
        self.assertFalse({w for _, widths in balanced() for w in widths} & {427, 472})

    def test_roster_does_not_split_trajectories(self):
        keys = ["450-a", "450-b", "425-a", "475-b", "475-c"]
        ordered = subset(keys, 5)
        self.assertEqual(sorted(ordered), list(range(5)))
        self.assertEqual(list(ordered[:3]), [0, 2, 3])
        np.testing.assert_array_equal(ordered[:3], subset(keys, 3))

    def test_privileged_measurements_are_strictly_past(self):
        x = torch.ones(17, 2, 12)
        y = prior_metrics(x, 5)
        self.assertEqual(tuple(y.shape), (5, 2, 15))
        self.assertFalse(y[0, :, :-1].any())
        x[8:] *= 15
        z = prior_metrics(x, 5)
        torch.testing.assert_close(y[:3], z[:3], atol=0, rtol=0)
        self.assertFalse(torch.equal(y[3], z[3]))

    def test_recovery_labels_and_history(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            data = SimpleNamespace(
                meta={"states": "inputs"},
                keys=["a", "b"],
                x=np.zeros((2, 6, 3)),
                c=np.zeros((2, 6)),
                index=np.arange(3),
                u=np.zeros((2, 6, 2)),
            )
            issued = np.full((3, 2, 2), 0.4)
            target = np.zeros_like(issued)
            target[1, 0] = 0.7
            valid = np.zeros((3, 2), dtype=bool)
            valid[1, 0] = True

            def write():
                file = folder / "corrections.npz"
                np.savez(
                    file,
                    state=data.x[:, :3].transpose(1, 0, 2),
                    issued=issued,
                    target=target,
                    valid=valid,
                    alive=np.ones_like(valid),
                )
                (folder / "config.json").write_text(
                    json.dumps(dict(source=data.meta, origin="actor"))
                )
                report = dict(
                    source="inputs",
                    origin="actor",
                    labels=sha(file),
                    audited=2,
                    oracle_n=1,
                    oracle_retained=1,
                    accepted=1,
                )
                (folder / "summary.json").write_text(json.dumps(report))

            write()
            base, extra, _ = courses(data, [folder], "cpu", False)
            self.assertEqual((base.count, extra.count), (2, 1))
            x, _, _, labels, active, actual = extra.select(torch.tensor([0]))
            self.assertEqual(len(x), 6)
            self.assertEqual(
                active[:, 0].tolist(), [False, True, False, False, False, False]
            )
            self.assertAlmostEqual(float(labels[1, 0, 0]), 0.7)
            self.assertAlmostEqual(float(actual[1, 0, 0]), 0.4)
            with self.assertRaises(ValueError):
                courses(data, [folder, folder], "cpu", False)
            target[1, 0] = issued[1, 0]
            write()
            with self.assertRaises(ValueError):
                verified(folder, data)

    def test_each_recovery_has_one_vote(self):
        class Actor:
            def context(self, *args):
                return None

            def sequence(self, x, ctx, memory):
                return torch.zeros_like(x), None

        y = torch.tensor([[[1.0], [0.25]], [[1.0], [0.5]]])
        mask = torch.tensor([[True, True], [True, False]])
        batch = (y, y[0], y[0], y, mask)
        loss = imitation(Actor(), batch, contribution=torch.tensor([1.0, 0.25]))
        self.assertAlmostEqual(float(loss), (1 + 0.25**3) / 1.25)
        with self.assertRaises(ValueError):
            imitation(Actor(), batch, contribution=torch.ones(1))
