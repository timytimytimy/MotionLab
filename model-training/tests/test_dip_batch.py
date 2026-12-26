import unittest
from types import SimpleNamespace

import numpy as np
import torch
from dip_backend import resolve
from dip_batch_task import VectorDip
from dip_curves import cubic
from muscle_qp import allocate


class BatchTest(unittest.TestCase):
    def test_dispatch(self):
        self.assertEqual(resolve(None), "reference")
        self.assertEqual(resolve("cuda"), "cones")
        self.assertEqual(resolve("cpu"), "newton")
        with self.assertRaises(ValueError):
            resolve("cpu", "hybrid")
        with self.assertRaises(ValueError):
            resolve("cuda", "reference")

    def test_hermite(self):
        x = np.array([-2.0, -0.1, 1.0, 1.1])
        y = x**3 - 2 * x + 1
        a, b, c, d = cubic(x, y, 3 * x * x - 2).T
        t = np.diff(x) * 0.75
        z = x[:-1] + t
        np.testing.assert_allclose(a + t * (b + t * (c + t * d)), z**3 - 2 * z + 1)
        np.testing.assert_allclose(2 * c + 6 * t * d, 6 * z)

    def test_recruitment_changes_active_set(self):
        generator = torch.Generator().manual_seed(7)
        n, k, m = 8, 6, 28

        def rand(*shape):
            return torch.randn(*shape, dtype=torch.double, generator=generator)

        w = VectorDip.__new__(VectorDip)
        w.b = SimpleNamespace(q=rand(n, k), v=rand(n, k), solve=torch.linalg.solve_ex)
        w.A = rand(k, m) / 6
        w.basis = rand(2, k)
        w.bias = rand(m).clamp(0, 1)
        w.mult = torch.zeros(n, k, dtype=torch.double)
        w.span = 1.0
        w.pos = w.vel = slice(None)
        w.q0 = 0.0
        w.eye = 0.01 * torch.eye(k, dtype=torch.double)
        w.filtered = torch.zeros(n, 2, dtype=torch.double)
        w.qp_error = torch.zeros(n)
        w.invalid = torch.zeros(n, dtype=torch.bool)
        for sign in [-1, 1]:
            action = rand(n, 4).clamp(-1, 1)
            action[:, -2] = sign
            u = w.command(action)
            self.assertFalse(w.invalid.any())
            y = 2 * sign * w.b.q + 0.1 * action[:, -1:] * w.b.v + w.filtered @ w.basis

            def cost(v, y=y):
                du = v - w.bias
                return 0.01 * du.square().sum(1) + (du @ w.A.T - y).square().sum(1)

            other = np.stack(
                [
                    allocate(w.A.numpy(), z.numpy(), w.bias.numpy())
                    for z in y + w.A @ w.bias
                ]
            )
            np.testing.assert_allclose(
                cost(u), cost(torch.tensor(other)), rtol=1e-7, atol=1e-8
            )

    def test_subtree_inertia_matches_dense_jacobian(self):
        from dip_rigid import Rigid

        # Free base, two siblings, and two coordinates on the same body.
        m = SimpleNamespace(
            nbody=4,
            nv=9,
            body_parentid=[0, 0, 1, 1],
            body_dofadr=[-1, 0, 6, 8],
            body_dofnum=[0, 6, 2, 1],
            dof_bodyid=np.array([1] * 6 + [2, 2, 3]),
            body_mass=np.array([0.0, 3.0, 2.0, 1.0]),
            body_ipos=np.zeros((4, 3)),
            body_iquat=np.tile([1.0, 0.0, 0.0, 0.0], (4, 1)),
            body_inertia=np.arange(12.0).reshape(4, 3),
            dof_armature=np.arange(9.0) * 0.1,
            dof_damping=np.zeros(9),
            opt=SimpleNamespace(gravity=[0.0, 0.0, -9.81]),
        )
        rig = Rigid(m, "cpu")
        gen = torch.Generator().manual_seed(24)
        poses = torch.randn(3, 4, 4, 3, dtype=torch.double, generator=gen)
        poses[:, :, 1:] = torch.eye(3)
        axes = torch.randn(3, 9, 2, 3, dtype=torch.double, generator=gen)
        mass, bias, x, _ = rig.dynamics(
            poses, axes, torch.zeros(3, 9, dtype=torch.double)
        )
        jt = rig.point(axes, x, rig.anc)
        jr = rig.anc[:, None, :] * axes[:, :, 0].mT[:, None]
        weighted = jt * rig.mass[:, None, None]
        expected = (jr.mT @ rig.inertia @ jr + jt.mT @ weighted).sum(1) + rig.arm
        torch.testing.assert_close(mass, expected, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(bias, -weighted.sum(1).mT @ rig.gravity)

    def test_profile_counts_nested_solver_once(self):
        from dip_profile import GraphTrace

        class Event:
            def __init__(self, time):
                self.time = time

            def elapsed_time(self, other):
                return other.time - self.time

            def synchronize(self):
                pass

        trace = GraphTrace()
        trace.events = [
            (label, Event(t))
            for t, label in [
                (0, "physics"),
                (1, "contact"),
                (2, "solve"),
                (5, None),
                (8, None),
                (10, None),
            ]
        ]
        trace.sample()
        self.assertEqual(trace.report(), {"physics": 3, "contact": 4, "solve": 3})

    def test_mass_candidate_requires_finite_small_residual(self):
        from dip_batch import Lu

        def solve(A, B, *, pivot):
            self.assertFalse(pivot)
            x = B.clone()
            x[1, 0, 0] += 1e-7
            x[2, 0, 0] = float("nan")
            return x, torch.tensor([0, 0, 0, 1], dtype=torch.int32)

        a = torch.eye(3, dtype=torch.double).repeat(4, 1, 1)
        _, status = Lu.positive(solve, a, a)
        self.assertEqual(status.tolist(), [0, 1, 1, 1])

    def test_condensed_contact_recovers_full_equations(self):
        from dip_batch import ContactBlock
        from dip_dynamics import HEIGHT, WIDTH, N, projected_step

        generator = torch.Generator().manual_seed(131)

        def rand(*shape):
            return torch.randn(*shape, dtype=torch.double, generator=generator)

        data = torch.zeros(3, HEIGHT, WIDTH, dtype=torch.double)
        keep = torch.arange(34)
        drop = torch.arange(34, N)
        R = rand(3, N, N) * 0.04
        data[:, :N, :N] = torch.eye(N) + R @ R.mT
        data[:, :N, N] = rand(3, N)
        data[:, N : N + 45] = rand(3, 45, WIDTH) * 0.1
        data[:, N + 45 : N + 93, :34] = rand(3, 48, 34) * 0.04
        data[:, N + 45 : N + 93, N] = rand(3, 48)
        data[:, -6, :93] = 0.8
        data[:, -5:-3, :34] = 0.03 * rand(3, 2, 34)
        data[:, -3:-1, :N] = rand(3, 2, N) * 1.0e-5
        data[:, -3:-1, N] = 0.0008
        block = ContactBlock(data, keep, drop, torch.linalg.solve_ex)
        x, status = block.advance(data, None, 6)
        a, _, res, _ = projected_step(data, None, None, None, 6)
        self.assertFalse(status.any())
        _, _, check, _ = projected_step(
            data, None, None, None, corrections=0, initial=x
        )
        self.assertLess(check.abs().max(), 1.0e-10)
        self.assertLess(res.abs().max(), 1.0e-10)
        torch.testing.assert_close(x, a, atol=1.0e-10, rtol=0)
        # A different structural support (including nonconsecutive axes)
        # must use the same equations without the 34-wide CUDA tile.
        extra = torch.tensor([80, 59, 47])
        wider = torch.cat([extra, keep])
        rest = drop[~torch.isin(drop, extra)]
        data[:, -5, 80] = 0.1
        data[:, N + 45, 59] = 0.02
        other = ContactBlock(data, wider, rest, torch.linalg.solve_ex)
        y, status = other.advance(data, None, 6)
        self.assertFalse(status.any())
        ref, _, _, _ = projected_step(data, None, None, None, 6)
        torch.testing.assert_close(y, ref, atol=1e-10, rtol=0)
        self.assertTrue(
            ContactBlock(data, keep, drop, torch.linalg.solve_ex).unsupported.all()
        )
        data[:, -5, 40] = 1.0
        self.assertTrue(block.advance(data, x, 1)[1].bool().all())
