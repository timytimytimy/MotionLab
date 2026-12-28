"""Observation parity, reset isolation, checkpoint identity and ablation coverage."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from motionlab.body.physics import mj, model
from motionlab.experiments.studies._shared.cycle_plan import (
    ARMS,
    CANDIDATES,
    FACTORS,
    FULL,
    load_policy,
)
from motionlab.experiments.studies._shared.environment import Batch
from motionlab.experiments.studies._shared.optim import assess
from motionlab.experiments.studies._shared.visit_archive import Visit, VisitArchive
from motionlab.experiments.studies.cycle.cycle_eval import edges


class CycleTests(unittest.TestCase):
    def test_factorial(self):
        self.assertEqual(len(ARMS), 8)
        self.assertEqual(len(list(edges())), 12)
        for k in FACTORS:
            self.assertEqual(sum(not ARMS[a][k] and ARMS[b][k] for a, b in edges()), 4)
        self.assertEqual(CANDIDATES["screened"], ARMS[FULL] | {"min_future": 8})

    def test_forecast_screen_never_crosses_end_or_resets(self):
        a = VisitArchive(
            mj.MjModel.from_xml_string("<mujoco/>"), np.array([0, 1]), 12, min_future=8
        )
        item = Visit(np.zeros(1), np.zeros(2), (60,), {})
        a.pending[0].append((20, 1, item))
        a._confirm(0, 19, False)
        self.assertEqual(sum(a.stats()["saved"]), 0)
        a._confirm(0, 20, True)
        self.assertFalse(a.pending[0])
        a.pending[0].append((20, 1, item))
        a._confirm(0, 1, False)
        self.assertFalse(a.pending[0])
        a.pending[0].append((20, 1, item))
        a._confirm(0, 20, False)
        self.assertEqual(list(a.banks[1, 60]), [item])

    def test_checkpoint_mode_and_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            net = torch.nn.Linear(1, 1)
            path = Path(folder) / "policy.pt"
            torch.save(
                {"cycle": FULL, "factors": ARMS[FULL], "policy": net.state_dict()}, path
            )
            self.assertTrue(load_policy(net, path, FULL).ground_feedback)
            with self.assertRaises(ValueError):
                load_policy(net, path, "parent")
            torch.save(
                {"cycle": FULL, "factors": ARMS["parent"], "policy": net.state_dict()},
                path,
            )
            with self.assertRaises(ValueError):
                load_policy(net, path, FULL)
            torch.save(net.state_dict(), path)
            self.assertFalse(load_policy(net, path).ground_feedback)

    def test_ground_is_only_policy_input_change(self):
        path = Path("runs/verified/web.npz")
        if not path.exists():
            self.skipTest("Requires local Web export")
        web = dict(np.load(path))
        m = model()
        a, b = [Batch(m, web, 7, n=3, ground=flag) for flag in (False, True)]
        old_contact = b.contact.copy()
        init = b.obs().numpy()
        np.testing.assert_array_equal(init[:, 799:801], (old_contact / 400).astype("f"))
        self.assertTrue(np.any(a.obs().numpy()[:, 799:801] != init[:, 799:801]))
        for _ in range(25):
            u = a.current["act"].copy()
            r, s = a.step(u), b.step(u)
            np.testing.assert_array_equal(
                a.obs().numpy()[:, :799], b.obs().numpy()[:, :799]
            )
            np.testing.assert_array_equal(
                a.obs().numpy()[:, 801:], b.obs().numpy()[:, 801:]
            )
            for k in r[0]:
                np.testing.assert_array_equal(r[0][k], s[0][k])
            for x, y in zip(r[1:], s[1:], strict=True):
                np.testing.assert_array_equal(x, y)
        b.reset(0, 0)
        np.testing.assert_array_equal(b.contact[0], b.sense.initial_contact(b.ds[0]))
        self.assertEqual(b.noise_age[0], 0)

    def test_independent_rollout_reads_last_contact_not_future(self):
        path = Path("runs/verified/web.npz")
        if not path.exists():
            self.skipTest("Requires local Web export")
        web = dict(np.load(path))
        m = model()
        goal = int(web["reset"][0, 0])
        env = Batch(m, web, 7, initial_rows=np.array([0]), ground=True)

        class Probe:
            ground_feedback = True

            def __init__(self):
                self.obs = []

            def __call__(self, x):
                self.obs.append(x.numpy().copy())
                return (x[:, 81:435],)

        with tempfile.TemporaryDirectory() as folder:
            net = Probe()
            assess(net, m, web, goal, Path(folder), "static")
            with np.load(Path(folder) / "static.npz") as trial:
                frames = np.concatenate(net.obs)
                np.testing.assert_array_equal(
                    frames[1:, 799:801],
                    (trial["loads"][:-1, :, :2].mean(1) / 400).astype("f"),
                )
                for x, u in zip(frames, trial["u"], strict=True):
                    np.testing.assert_array_equal(x, env.obs().numpy()[0])
                    if env.step(u[None])[1][0]:
                        break


if __name__ == "__main__":
    unittest.main()
