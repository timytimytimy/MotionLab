import unittest
from types import SimpleNamespace

import torch
from dip_batch import Batch
from lifters_inference import GraphInference


class AccelerationTest(unittest.TestCase):
    def test_rejected_proposal_never_committed(self):
        b = Batch.__new__(Batch)
        b.state = ("q",)
        b.q = torch.tensor([[1.0], [2.0]])
        b.lifters = True
        b.retry_count = b.backoff = b.fast_misses = 0
        b.fast = SimpleNamespace()
        calls = []

        def attach(candidate, label, delta):
            candidate.command = torch.zeros_like(b.q)
            candidate.needs_retry = torch.zeros(2, dtype=torch.bool)
            candidate.work = SimpleNamespace(q=b.q.clone())

            def replay():
                calls.append(label)
                candidate.work.q.copy_(b.q + delta * candidate.command)

            candidate.graph = SimpleNamespace(replay=replay)

        attach(b, "baseline", 1)
        attach(b.fast, "short", 10)
        b.fast.needs_retry[0] = True
        address = b.q.data_ptr()
        b.replay(torch.ones_like(b.q))
        self.assertEqual(calls, ["short", "baseline"])
        self.assertEqual(b.q.tolist(), [[2.0], [3.0]])
        self.assertEqual(address, b.q.data_ptr())
        b.backoff = 0
        b.fast.needs_retry.zero_()
        b.replay(torch.ones_like(b.q))
        self.assertEqual(calls[-1], "short")
        self.assertEqual(b.q.tolist(), [[12.0], [13.0]])
        self.assertEqual(address, b.q.data_ptr())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph")
    @torch.no_grad()
    def test_capture_reads_updated_weights_preserves_history(self):
        class Policy(torch.nn.Linear):
            def parameters_for_action(self, x):
                return (self(x),)

        p = Policy(4, 3).double().cuda()
        x = torch.randn(2, 4, device="cuda", dtype=torch.double)
        g = GraphInference(p, x)
        first = g(x)[0]
        expected = p(x)
        p.bias.add_(1)
        x.add_(2)
        torch.testing.assert_close(g(x)[0], p(x), atol=0, rtol=0)
        torch.testing.assert_close(first, expected, atol=0, rtol=0)
        with self.assertRaises(ValueError):
            g(x[:1])
