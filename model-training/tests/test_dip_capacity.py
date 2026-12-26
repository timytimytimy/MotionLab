import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("stable_baselines3"), "optional PPO")
class Capacity(unittest.TestCase):
    def test_named_teacher_and_control(self):
        from dip_capacity import extend

        rng = np.random.default_rng(31)
        names = list("abcdefghijklmnop")
        teacher = {"names": names[:14], "factor": rng.normal(size=(14, 24))}
        base = np.eye(2, 12) * 2**0.5
        A = rng.normal(size=(12, 16))
        result = extend(base, A, names, teacher, False)
        np.testing.assert_array_equal(result[:2], base)
        np.testing.assert_allclose(result @ result.T, 2 * np.eye(10), atol=1e-12)
        np.testing.assert_allclose(
            result, extend(base, A[:, ::-1], names[::-1], teacher, False)
        )
        self.assertFalse(np.allclose(result, extend(base, A, names, teacher, True)))
        with self.assertRaises(ValueError):
            extend(base, A, names[1:], teacher, False)

    def test_first_terminal_before_hold_end(self):
        from dip_capacity import split

        reports = np.zeros((10, 2, 7))
        reports[1, 0, :2] = 1
        reports[9, 0, 3] = 1
        reports[9, 1, [0, 2]] = 1
        e = split(np.zeros((3, 2, 9)), np.zeros((2, 2, 4)), np.ones((2, 2)), reports, 5)
        self.assertFalse(e[0][0]["success"])
        self.assertFalse(e[0][0]["valid"])
        self.assertEqual(e[0][0]["frames"], 2)
        self.assertEqual(len(e[0][1]["rewards"]), 1)
        self.assertEqual(e[1][0]["steps"], 2)
        self.assertTrue(e[1][0]["cut"])
        self.assertEqual(len(e[1][1]["states"]), 3)

    def test_padding_cannot_poison_live_policy(self):
        from types import SimpleNamespace as NS

        import torch
        from dip_capacity import rollout

        b = NS(
            n=2,
            device="cpu",
            state=[],
            init=[],
            put=torch.tensor,
            errors=torch.zeros(2, 1),
        )
        z = torch.zeros(2)
        w = NS(
            b=b,
            basis=[1],
            horizon=2,
            reset=lambda: torch.ones(2, 1),
            done=z.bool(),
            filtered=z[:, None].clone(),
            mult=z[:, None].clone(),
            lock=z,
            peak=z,
            qp_error=z,
        )

        def step(action, load):
            cut = torch.tensor([False, bool(w.done[0])])
            w.invalid = torch.tensor([True, False])
            w.done |= cut | w.invalid
            return (
                torch.tensor([[float("nan")], [1.0]]),
                z + 1,
                w.invalid,
                cut,
                z.bool(),
            )

        def policy(x):
            self.assertTrue(torch.isfinite(x).all())
            return NS(distribution=torch.distributions.Normal(x.repeat(1, 3), 1))

        w.step = step
        g = NS(
            hold=1,
            rich=False,
            rows=slice(None),
            indices=[0, 1, 2],
            columns=[0],
            scale=1,
            center=0,
            model=NS(policy=NS(get_distribution=policy)),
        )
        rollout(w, [g], [(0, 0)] * 2, 0, 7)
        self.assertFalse(g.episodes[0][0]["valid"])
        self.assertEqual(g.episodes[1][0]["steps"], 2)
        self.assertTrue(g.episodes[1][0]["valid"])
