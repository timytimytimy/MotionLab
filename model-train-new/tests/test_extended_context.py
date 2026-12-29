import unittest
import torch
from motionlab.training.extended_context import factor_update
from motionlab.models.initial_features import InitialFeatures


class NewContext(unittest.TestCase):
    def test_no_other_subject_in_single_decision(self):
        x = torch.randn(6, 8, dtype=torch.double)
        model = InitialFeatures(
            torch.zeros((3, 8)).double(),
            torch.ones(8).double(),
            torch.randn(4, 10).double(),
            torch.tensor(1.0).double(),
        )
        labels = torch.arange(len(x)) % 3
        together = model(x, labels)
        for i in range(len(x)):
            torch.testing.assert_close(together[i], model(x[i], labels[i]))
        with self.assertRaises(ValueError):
            model(x[:, :4], labels)

    def test_preserves_frozen_inputs(self):
        g = torch.Generator().manual_seed(19)

        def rand(*shape):
            return torch.randn(*shape, generator=g, dtype=torch.float64)

        x = rand(14, 50)
        u = rand(15, 50)
        residual = rand(15, 3, 6)
        a, b = factor_update(x, u, residual, len(u), 1.0e-10)
        self.assertLess((x @ a).abs().max().item(), 1.0e-12)
        torch.testing.assert_close(
            (u @ a @ b.flatten(1)).reshape_as(residual), residual
        )
        with self.assertRaises(ValueError):
            factor_update(x, u, residual, 4, 0.0)

    def test_low_rank_has_no_sample_table(self):
        x = torch.eye(12, dtype=torch.float64)
        r = torch.arange(1, 9, dtype=torch.float64)[:, None, None] * torch.ones(
            (1, 3, 4)
        )
        k, v = factor_update(x[:4], x[4:], r, 1, 1.0e-9)
        self.assertEqual(k.shape, (12, 1))
        self.assertEqual(v.shape, (1, 3, 4))
        torch.testing.assert_close((x[4:] @ k @ v.flatten(1)).reshape_as(r), r)
