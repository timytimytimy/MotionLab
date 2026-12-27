import unittest
from types import SimpleNamespace

import torch
from web_reference import build
from web_start import initialize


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

    def test_arm_reference_requires_balance(self):
        with self.assertRaisesRegex(ValueError, "balance"):
            build(None, None, None, lift_hands=True)
