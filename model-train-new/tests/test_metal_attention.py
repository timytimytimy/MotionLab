"""Tiled attention is local to a Metal replica. FP32 results include tail rows."""

import argparse
import unittest

import torch

from motionlab.experiments.tracking import arguments, settings
from motionlab.infra.policy_execution import HeadExecution
from motionlab.infra.metal_attention import tiled_forward


class MetalAttention(unittest.TestCase):
    def test_no_global_override_or_cpu_rewrite(self):
        layer = torch.nn.MultiheadAttention(128, 4, batch_first=True)
        original = layer.forward.__func__
        HeadExecution(layer, "cpu", 4)
        with self.assertRaisesRegex(ValueError, "replica"):
            HeadExecution(layer, "cpu", 4, metal_attention=True)
        self.assertIs(layer.forward.__func__, original)
        p = argparse.ArgumentParser()
        arguments(p)
        options = [
            "refs",
            "out",
            "--updates",
            "1",
            "--decisions-per-batch",
            "32",
            "--lattice-learn",
            "both",
        ]
        self.assertFalse(hasattr(settings(p.parse_args(options)), "metal_attention"))
        with self.assertRaisesRegex(ValueError, "mps"):
            settings(p.parse_args([*options, "--metal-attention"]))

    @unittest.skipUnless(torch.backends.mps.is_available(), "Requires Metal")
    def test_forward_and_adjoint(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(18)
        layer = torch.nn.MultiheadAttention(128, 4, batch_first=True)
        fast = HeadExecution(layer, "mps", 2, metal_attention=True).net
        self.assertIs(fast.forward.__func__, tiled_forward)
        self.assertNotIn("forward", vars(layer))
        self.assertEqual(list(layer.state_dict()), list(fast.state_dict()))
        for n, m in ((403, 403), (354, 354), (354, 403), (9, 15), (16, 8), (1, 9)):
            with self.subTest(n=n, m=m):
                q = torch.randn(2, n, 128, requires_grad=True)
                k = q if n == m else torch.randn(2, m, 128, requires_grad=True)
                a = q.detach().to("mps").requires_grad_()
                b = a if k is q else k.detach().to("mps").requires_grad_()
                layer.zero_grad()
                fast.zero_grad()
                ref = layer(q, k, k, need_weights=False)[0]
                got = fast(a, b, b, need_weights=False)[0]
                torch.testing.assert_close(got.cpu(), ref, atol=2e-6, rtol=1e-5)
                grad = torch.randn_like(ref)
                ref.backward(grad)
                got.backward(grad.to("mps"))
                for src, dest in zip(
                    [q, k, *layer.parameters()], [a, b, *fast.parameters()], strict=True
                ):
                    err = (
                        src.grad - dest.grad.cpu()
                    ).norm() / src.grad.norm().clamp_min(1e-6)
                    self.assertLess(err.item(), 1e-5)
        # Unsupported masks and attention scores use the stock implementation.
        z = torch.randn(2, 11, 128).to("mps")
        mask = torch.triu(torch.ones(11, 11, dtype=torch.bool), diagonal=1).to("mps")
        with torch.no_grad():
            torch.testing.assert_close(
                fast(z, z, z, attn_mask=mask),
                torch.nn.MultiheadAttention.forward(fast, z, z, z, attn_mask=mask),
                atol=0,
                rtol=0,
            )
