import unittest

import numpy as np
import torch

from motionlab.body.physics import model
from motionlab.experiments.studies._shared.bilateral import SharedAgent, local_view
from motionlab.experiments.studies._shared.credit import DescentCredit
from motionlab.experiments.studies._shared.network import Agent, synergy


class DeferredCredit(unittest.TestCase):
    def test_payout_is_causal_bounded_and_per_episode(self):
        credit = DescentCredit(2)

        def call(speed, depth, fail=(False, False), new=0.0):
            cur = {"depth": np.asarray(depth), "v": np.array([[0.0, 0.0, -speed]] * 2)}
            terms = {
                "descent": np.full(2, new),
                "tracking": np.zeros(2),
                "coordination": np.zeros(2),
            }
            credit.settle(
                terms,
                {"depth": cur["depth"] - 1},
                cur,
                np.array([60, 60]),
                np.array([60, 60]),
                np.array(fail),
            )
            return terms

        earned = call(300, [60, 60], new=2.5)
        np.testing.assert_allclose(earned["released"], 0)
        np.testing.assert_allclose(earned["withheld"], -1.875)
        call(200, [62, 80])
        rest = call(0, [60, 60])
        np.testing.assert_allclose(credit.paid, [1.875, 0])
        self.assertGreater(rest["released"][0], 0)
        np.testing.assert_allclose(call(0, [60, 60])["released"], 0)
        credit.reset(0)
        np.testing.assert_allclose(credit.bank, [0, 1.875])
        np.testing.assert_array_equal(credit.overshot, [False, True])
        call(300, [60, 60], new=1.0)
        np.testing.assert_allclose(call(0, [60, 60], fail=(True, False))["released"], 0)


class Bilateral(unittest.TestCase):
    def test_side_local_view_and_independent_readout(self):
        x = torch.zeros(1, 804)
        x[0, 27] = 0.25
        x[0, 34] = 0.75
        x[0, 76] = 0.125
        x[0, 799:801] = torch.tensor([1.0, 0.5])
        local = local_view(x)
        self.assertEqual(local.shape, (1, 2, 206))
        torch.testing.assert_close(local[0, :, 3], torch.tensor([0.25, 0.75]))
        torch.testing.assert_close(local[0, :, 103], torch.tensor([0.75, 0.25]))
        torch.testing.assert_close(local[0, :, 99], torch.tensor([1.0, 0.5]))
        torch.testing.assert_close(local[0, :, 200], torch.tensor([0.125, -0.125]))

    def test_shared_output_reload_and_gradients(self):
        from pathlib import Path

        p = Path("runs/verified/web.npz")
        if not p.is_file():
            self.skipTest("private assets required")
        m = model()
        torch.manual_seed(1)
        a = Agent(synergy(m, np.load(p)["stand"]))
        c = SharedAgent(m, a)
        x = torch.zeros(2, 804)
        x[1, 799] = 1.0
        mean = c(x)[0]
        self.assertEqual(mean.shape, (2, 354))
        torch.testing.assert_close(mean[:, :274], a(x)[0][:, :274])
        self.assertGreater((mean[1, 274:314] - mean[1, 314:]).abs().max().item(), 0)
        for ix in (274, 314):
            c.zero_grad()
            c(x)[0][1, ix : ix + 40].sum().backward()
            self.assertGreater(c.legs["local"][0].weight.grad.abs().sum(), 0.0)
        other = SharedAgent(m, a)
        other.load_state_dict(c.state_dict())
        torch.testing.assert_close(other(x)[0], mean)


class PairedEvaluation(unittest.TestCase):
    def test_fixed_depth_requires_both_sides_to_reach_it(self):
        from motionlab.experiments.studies._shared.turns import GOALS, SEEDS, paired

        base = {
            "gap_400_deg": 1.0,
            "valid_ms": 500,
            "reached": 0,
            "brake": 0,
            "turn": 0,
            "success": 0,
        }
        records = [
            {
                **base,
                "arm": arm,
                "goal_mm": goal,
                "seed": seed,
                "gap_24mm_deg": None
                if arm == "C" and seed == 42
                else (2 if arm == "C" else 4),
            }
            for arm in "ABCD"
            for goal in GOALS
            for seed in SEEDS
        ]
        pair = next(
            r
            for r in paired(records)
            if r["first"] == "A"
            and r["second"] == "C"
            and r["metric"] == "gap_24mm_deg"
        )
        self.assertEqual(pair["paired"], 8)
        self.assertEqual(pair["second_lower"], 8)
        self.assertEqual(pair["mean_second"], 2)
