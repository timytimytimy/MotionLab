import unittest
from types import SimpleNamespace

import torch
from squat_sampling import hip_gap
from web_reference import build
from web_start import initialize
from web_widths import LocalResidual, ResidualShepard


class StartTest(unittest.TestCase):
    def test_matched_heads(self):
        p = SimpleNamespace(head=torch.nn.Linear(3, 438, bias=False))
        original = p.head.weight.detach().clone()
        initialize(p, "bc")
        torch.testing.assert_close(p.head.weight, original)
        initialize(p, "initial")
        torch.testing.assert_close(p.head.weight, original[:, :1].expand_as(original))
        self.assertTrue(p.head.weight.requires_grad)
        with self.assertRaises(ValueError):
            initialize(p, "other")

    def test_residual_preserves_clone(self):
        for cls in (ResidualShepard, LocalResidual):
            x = torch.eye(3, dtype=torch.float64)
            p = cls(torch.nn.Identity(), x, embedded=True)
            p.embed = lambda rows: rows
            with torch.no_grad():
                p.head.weight.uniform_(0, 1)
                p.head.weight[0].zero_()
            expected = p.head.weight.detach().T.clone()
            initialize(p, "local" if cls is LocalResidual else "residual")
            dist, _ = p(x)
            torch.testing.assert_close(dist.mean, expected)
            self.assertTrue((dist.scale > 0).all())
            dist.mean.sum().backward()
            self.assertTrue((p.head.weight.grad > 0).all())
            self.assertIsNone(p.clone.grad)
            if cls is LocalResidual:
                self.assertEqual(p.features(x[:1] + 0.25).count_nonzero(), 2)

    def test_higher_hip_counts(self):
        z = {"femur_r": 0.4, "tibia_r": 0.5, "femur_l": 0.6, "tibia_l": 0.52}
        d = SimpleNamespace(body=lambda key: SimpleNamespace(xpos=[0, 0, z[key]]))
        self.assertAlmostEqual(hip_gap(d), 0.08)

    def test_arm_reference_requires_balance(self):
        with self.assertRaisesRegex(ValueError, "balance"):
            build(None, None, None, lift_hands=True)
