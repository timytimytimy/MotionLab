import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from motionlab.data.transition_visits import merge_transitions, collect


class MatchedPhysics(unittest.TestCase):
    def test_counterfactual_uses_same_action(self):
        # Dynamics y = x + action. Perturbation must propagate unchanged,
        # not include a second injected exploratory command.
        class Paired:
            def __init__(self, w, n, k):
                self.subjects = torch.arange(n).repeat(k)

            def branch(self, base, current, nominal, trial, it):
                ix = self.subjects
                signals = torch.zeros((len(base), it, 1))
                stop = signals[ix].clone()
                stop[-1, 0, 0] = 1
                return (
                    (base + nominal, current + trial, current + nominal[ix]),
                    (signals, signals[ix], stop),
                )

        env = SimpleNamespace(m=SimpleNamespace(nq=1, nv=0, na=1))
        with patch("motionlab.data.transition_visits.PairedContinuations", Paired):
            data = collect(
                env,
                torch.zeros(3, 1, 2),
                torch.zeros(3, 1, 2),
                [4, 4, 1],
                lambda s, reset, ids: torch.ones(2, 2) * 0.1,
                torch.ones(1, 3, 1, 1),
                torch.zeros(1, dtype=torch.long),
                (torch.tensor([0]), torch.ones(1)),
                torch.ones(1, 3),
                torch.zeros(3, 2, 2),
                lambda y: y[..., 0] > 0,
                lambda diff: torch.linalg.norm(diff, dim=1),
            )
        np.testing.assert_array_equal(data["X"], data["Y"])
        self.assertFalse(data["valid"][0].any())
        self.assertFalse(data["valid"][:, 1].any())
        self.assertEqual(int(data["valid"].sum()), 2)
        self.assertAlmostEqual(data["X"][2, 0, 0], 0.2)

    def test_invalid_rows_and_scale(self):
        base = dict(X=np.ones((1, 2, 1)), Y=np.zeros((1, 2, 1)))
        a = np.array([[[99.0], [np.nan]]])
        result = merge_transitions(base, a, 2 * a, np.array([[True, False]]))
        np.testing.assert_allclose(result["X"].ravel(), [1, 1, 1, 0])
        np.testing.assert_allclose(result["Y"].ravel(), [0, 0, 2, 0])
        self.assertEqual(base["X"].shape, (1, 2, 1))
