import unittest
from types import SimpleNamespace

import torch
from command_actor import Actor, Direct
from direct_probe import inputs
from torch import nn


class CommandTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(59)
        torch.set_num_threads(1)
        self.names = [str(i) for i in range(436)]
        self.request = torch.tensor([[1.0, 0.0, 0.0]])

    def test_mapping(self):
        t = SimpleNamespace(dec=nn.Linear(2141 + 32, 354), obs_norm=nn.Identity())
        n = self.names
        actor = Actor(t, n[:354], n[::-1], n[354:416], n[416:])
        x = torch.randn(1, 2141)
        h = torch.randn(1, 204)
        s = torch.randn(1, 60)
        z = torch.randn(1, 32).tanh()
        y = actor.decode(x, z, h, s).flip(-1)
        torch.testing.assert_close(y[:, :354], t.dec(torch.cat([z, x], -1)).sigmoid())
        torch.testing.assert_close(y[:, 354:], torch.full((1, 82), 0.1))
        actor(x, self.request, h, s).square().mean().backward()
        self.assertIsNone(actor.dec.weight.grad)
        for layer in (actor.command.net[0], actor.hand[-1], actor.shoulder[-1]):
            self.assertGreater(layer.weight.grad.norm(), 0)
        with self.assertRaises(ValueError):
            Actor(t, n[:354], n, n[354:416], n[416:]).load_state_dict(
                actor.state_dict()
            )

    def test_no_extra_keys(self):
        with self.assertRaises(ValueError):
            inputs({"qpos": [], "qvel": [], "activation": [], "phase": 3}, None, None)

    def test_direct(self):
        m = Direct(self.names)
        q = torch.randn(1, 136)
        vel = torch.randn(1, 135)
        act = torch.rand(1, 436)
        u = m(q, vel, act, act, self.request)
        q[:, :2] += 1.0
        q[:, 3:7] *= -1
        torch.testing.assert_close(u, m(q, vel, act, act, self.request), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            m(q, vel, act, act, torch.tensor([[2.0, 0.0, 0.0]]))
        with self.assertRaises(ValueError):
            Direct(self.names[::-1]).load_state_dict(m.state_dict())

    def test_expanded(self):
        names = [str(i) for i in range(438)]
        m = Direct(names)
        q = torch.zeros(2, 136)
        q[:, 4] = torch.tensor([1.0, -1.0])
        a = torch.zeros(2, 438)
        y = m(q.requires_grad_(), torch.zeros(2, 135), a, a, self.request.expand(2, -1))
        torch.testing.assert_close(y[0], y[1], rtol=0, atol=0)
        y.mean().backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        with self.assertRaises(ValueError):
            m(
                torch.zeros_like(q),
                torch.zeros(2, 135),
                a,
                a,
                self.request.expand(2, -1),
            )
        t = SimpleNamespace(dec=nn.Linear(2173, 354), obs_norm=nn.Identity())
        actor = Actor(t, names[:354], names[::-1], names[354:416], names[416:])
        x = torch.randn(1, 2141)
        h = torch.randn(1, 204)
        s = torch.randn(1, 64)
        out = actor(x, self.request, h, s)
        self.assertEqual(out.shape, (1, 438))
        torch.testing.assert_close(out[:, :84], torch.full((1, 84), 0.1))
        with self.assertRaises(ValueError):
            actor(x, self.request, h, s[:, :60])
