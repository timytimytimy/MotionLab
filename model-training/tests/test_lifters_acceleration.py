import unittest
from types import SimpleNamespace

import torch
from dip_batch import Batch
from lifters_inference import GraphInference


class AccelerationTest(unittest.TestCase):
    def test_packed_recovery_restores_rejected_lanes_before_full_solve(self):
        from unittest.mock import patch

        b = Batch.__new__(Batch)
        b.state = ("q",)
        b.q = torch.arange(6.0)[:, None]
        b.lifters = True
        b.retry_count = b.recovered = b.recovery_calls = 0
        b.command = torch.zeros_like(b.q)
        b.needs_retry = torch.tensor([0, 1, 0, 1, 1, 0], dtype=torch.bool)
        b.graph = SimpleNamespace(replay=lambda: None)
        b.work = SimpleNamespace(q=b.q + 100)
        c = b.recovery = SimpleNamespace(
            n=2,
            q=b.q[:2].clone(),
            command=b.command[:2].clone(),
            work=SimpleNamespace(q=b.q[:2].clone()),
        )

        def replay():
            c.work.q.copy_(c.q + 10 * c.command)
            c.valid = c.q[:, 0] != 3

        c.graph = SimpleNamespace(replay=replay)

        def solve(retry, cmd, *args, **kwargs):
            self.assertEqual(retry.q.tolist(), [[3.0]])
            retry.q += cmd

        with patch.object(Batch, "tick", solve):
            b.replay(b.q + 1)
        self.assertEqual(b.q.flatten().tolist(), [100, 21, 102, 7, 54, 105])
        self.assertEqual((b.recovered, b.recovery_calls), (2, 2))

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
        b.fast.unsettled = torch.tensor([True, False])
        address = b.q.data_ptr()
        b.replay(torch.ones_like(b.q))
        self.assertEqual(calls, ["short", "baseline"])
        self.assertEqual(b.q.tolist(), [[2.0], [3.0]])
        self.assertEqual(address, b.q.data_ptr())
        b.backoff = 0
        b.fast.unsettled.zero_()
        b.replay(torch.ones_like(b.q))
        self.assertEqual(calls[-1], "short")
        self.assertEqual(b.q.tolist(), [[12.0], [13.0]])
        self.assertEqual(address, b.q.data_ptr())

        # A fixed candidate which fails certification is recomputed
        # from the original state, never from the short graph output.
        b.fast.needs_retry[0] = True

        def solve(self, cmd, *args, **kwargs):
            self.q += cmd
            calls.append("retry")

        from unittest.mock import patch

        with patch.object(Batch, "tick", solve):
            b.replay(torch.ones_like(b.q))
        self.assertEqual(calls[-2:], ["short", "retry"])
        self.assertEqual(b.q.tolist(), [[13.0], [23.0]])

    def test_contact_refinement_keeps_complementary_reaction(self):
        from dip_dynamics import HEIGHT, WIDTH, N, projected_step

        # A lower stop at x=0 balances a load of -2. A pure primal restart
        # sees zero penetration and incorrectly drops the stop on correction 1.
        data = torch.zeros(2, HEIGHT, WIDTH, dtype=torch.double)
        data[:, :N, :N] = torch.eye(N)
        data[:, 0, N] = torch.tensor([-2.0, 1.0])
        ids = torch.tensor([0])
        rows = data.new_zeros(2, 4, N)
        rows[:, 0, 0] = 1.0
        rows[:, 1, 0] = -1.0
        rhs = data.new_full((2, 4), -5.0)
        rhs[:, 0] = 0.0
        history = []

        def run(guess=None, initial_lam=None):
            return projected_step(
                data,
                None,
                None,
                None,
                1,
                torch.linalg.solve_ex,
                initial=guess,
                initial_lam=initial_lam,
                unilateral=(rows, rhs, 0.0005, ids),
                reaction_history=history,
            )

        a, _, _, status = run()
        self.assertFalse(status.any())
        self.assertEqual(history[0][:, 0].tolist(), [2.0, 0.0])
        resumed, _, res, status = run(a, history[0])
        torch.testing.assert_close(resumed, a, rtol=0, atol=0)
        self.assertFalse(status.any())
        self.assertFalse(res.any())
        self.assertTrue(run(a)[3][0])

    def test_prefix_matches_independent_three_round_solve(self):
        from dip_dynamics import HEIGHT, WIDTH, N, projected_step

        gen = torch.Generator().manual_seed(11)
        data = torch.zeros(3, HEIGHT, WIDTH, dtype=torch.double)
        data[:, :N, :N] = torch.eye(N)
        data[:, :N, N] = torch.randn(3, N, generator=gen, dtype=torch.double)
        data[:, N : N + 93] = (
            torch.randn(3, 93, WIDTH, generator=gen, dtype=torch.double) * 0.03
        )
        data[:, -6, :93] = 0.8
        ids = torch.tensor([0, 2, 4])
        basis = torch.eye(N, dtype=torch.double)[ids].expand(3, -1, -1)
        rows = torch.cat([basis, -basis, basis[:, :2] * 0], 1)
        # Include an infeasible shoulder row. Prefix must preserve the
        # complementarity failure as well as the accelerations and residual.
        rhs = data.new_full((3, 8), -0.2)
        rhs[1, -1] = 1

        def run(n, prefix=None):
            return projected_step(
                data,
                None,
                None,
                None,
                n,
                torch.linalg.solve_ex,
                unilateral=(rows, rhs, 0.0005, ids),
                prefix=prefix,
            )

        prefix = []
        six = run(6, prefix)
        torch.testing.assert_close(six, run(6), rtol=0, atol=0)
        torch.testing.assert_close(prefix[0], run(3), rtol=0, atol=0)
        self.assertTrue(prefix[0][3][1].item())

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
