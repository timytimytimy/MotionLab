"""Verify the canonical output law, causal histories and paired optimizer replay."""

import argparse
import unittest
from copy import deepcopy
from types import SimpleNamespace

import torch
from torch.distributions import MultivariateNormal, kl_divergence

from motionlab.experiments.tracking import (
    Session,
    arguments,
    restore_policy,
    settings,
    verify_snapshot,
)
from motionlab.infra.policy_execution import HeadExecution
from motionlab.models.body_transformer import BodyTransformer
from motionlab.models.dense_expert import DenseActor, DenseExpert, flatten
from motionlab.training.actor_critic import Sequence
from motionlab.training.output_lattice import (
    OutputLattice,
    joint_kl,
    law,
    log_probability,
)
from motionlab.training.window_ppo import prepare
from tests.test_body_transformer import synthetic


def options(*extra):
    p = argparse.ArgumentParser()
    arguments(p)
    return settings(
        p.parse_args(
            [
                "in",
                "out",
                "--updates",
                "20",
                "--decisions-per-batch",
                "2048",
                "--expert",
                "kinesis",
                *extra,
            ]
        )
    )


def make():
    return DenseExpert(
        DenseActor(synthetic(), target_shape=(10, 12), widths=(32, 24, 16, 16, 8, 8))
    )


def library():
    return SimpleNamespace(layout=synthetic(), fresh=lambda args: make())


@torch.no_grad()
def draw(policy, ex):
    state = torch.randn(5, 4, 20)
    actor = policy.actor
    initial = actor.context(torch.randn(4, 6), state[0])
    targets = torch.randn(5, 4, 10, 12)
    length = torch.tensor([5, 2, 4, 1])
    duration = (torch.arange(5)[:, None] < length).float()
    terminal = torch.arange(5)[:, None] + 1 == length
    terminal[-1, 0] = False
    lattice = OutputLattice()
    memory = None
    rows = []
    for t, s in enumerate(state):
        out, raw, memory, extra = lattice.step(
            policy,
            s,
            actor.tracking(initial, targets[t]),
            memory,
            torch.randn(4, 3),
            torch.randn(4, 8),
            heads=ex.active(duration[t] > 0),
        )
        rows.append((memory.issued, raw, out.mean, out.std, out.value, extra))
    issued, raw, mean, std, value, extra = map(torch.stack, zip(*rows, strict=True))
    return Sequence(
        state,
        actor.tracking(initial, targets),
        issued,
        raw,
        mean,
        std,
        value,
        torch.randn(5, 4),
        duration,
        terminal,
        torch.randn(4),
        lattice,
        extra,
        lattice.snapshot(policy),
    )


class DenseControl(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(127)

    def test_preset_can_never_mix_the_two_probability_laws(self):
        a = options()
        self.assertEqual(
            (a.epochs, a.lr, a.value_lr, a.gamma, a.gae_lambda, a.chunk_size),
            (10, 5e-5, 3e-4, 0.99, 0.95, 4096),
        )
        self.assertFalse(hasattr(a, "max_kl"))
        self.assertFalse(hasattr(a, "lattice_share"))
        for flag in (
            ["--lattice-learn", "both"],
            ["--lattice-share", "0.1"],
            ["--metal-attention"],
            ["--max-kl", "0.2"],
            ["--sigma", "0.1"],
        ):
            with self.assertRaises(ValueError):
                options(*flag)

    def test_kinesis_matrix_density_and_gradients(self):
        a = make().actor
        with torch.no_grad():
            a.log_std.normal_(0, 0.25)
        w = a.action_weight.double()
        ls = a.log_std.double().exp()
        covariance = (w * ls[3:].square()) @ w.T + ls[:3].square().diag()
        mu = torch.randn(11, 3, dtype=torch.double, requires_grad=True)
        raw = torch.randn_like(mu) * 2
        reference = MultivariateNormal(mu, covariance_matrix=covariance)
        L, share = law(a)
        self.assertTrue(0 < share < 1)
        torch.testing.assert_close(4 * L @ L.T, covariance)
        observed = log_probability(L, (mu + 1) * 0.5, (raw + 1) * 0.5) - 3 * torch.log(
            torch.tensor(2.0, dtype=torch.double)
        )
        expected = reference.log_prob(raw)
        torch.testing.assert_close(observed, expected)
        inputs = (a.action_weight, a.log_std, mu)
        expected_grad = torch.autograd.grad(expected.sum(), inputs)
        actual_grad = torch.autograd.grad(observed.sum(), inputs)
        for p, q in zip(expected_grad, actual_grad, strict=True):
            torch.testing.assert_close(p, q, atol=1e-6, rtol=1e-5)
        new = MultivariateNormal(mu + 0.1, covariance_matrix=covariance * 0.75)
        got = joint_kl(L, mu * 0.5, L * 0.75**0.5, (mu + 0.1) * 0.5)
        self.assertAlmostEqual(
            got, float(kl_divergence(reference, new).detach().mean()), places=9
        )

    def test_online_inputs_match_original_actor_and_valid_replay(self):
        model = make()
        actor = model.actor
        original = BodyTransformer(
            synthetic(),
            rich=False,
            target_shape=(10, 12),
            width=8,
            depth=1,
            decoder_depth=1,
        )
        b = draw(model, HeadExecution(model, "cpu", 3))
        live = b.duration > 0
        self.assertTrue(((b.raw[live] < 0) | (b.raw[live] > 1)).any())
        self.assertEqual(b.rows.numel(), 0)
        args = (b.state, b.context, b.issued, 0, len(b.state), lambda z, c: (z, c))
        ref = original._replay(*args, live=live)
        part = prepare(model, b, gamma=0.99)
        torch.testing.assert_close(part.frames, ref[0][live], atol=0, rtol=0)
        torch.testing.assert_close(part.condition, ref[1][live], atol=0, rtol=0)
        X = flatten(part.frames, part.condition)
        torch.testing.assert_close(actor.unbounded(X), b.mean[live])
        torch.testing.assert_close(model.critic(X).squeeze(-1), b.value[live])
        self.assertEqual(int(actor.norm.count), 0)
        original_x = X.clone()
        b.issued[-1].fill_(0.999)
        changed = actor._replay(*args, live=live)
        torch.testing.assert_close(flatten(*(v[live] for v in changed)), original_x)
        self.assertTrue(set(actor.parameters()).isdisjoint(model.critic.parameters()))

    def fit(self, device):
        args = options()
        lib = library()
        s = Session(lib, args, "cpu")
        ex = HeadExecution(s.policy, device, 3)
        b = draw(s.policy, ex)
        initial = deepcopy(s.policy.state_dict())
        data = prepare(s.policy, b, **s.discount)
        res = s.update_windows(s.ppo, [data], ex, s.lattice, 10)
        self.assertEqual(res["scales"], [1.0] * 10)
        self.assertEqual(res["normalizer_count"], 120)
        self.assertLessEqual(res["replay_error"], 0.005)
        self.assertEqual(res["decisions"], 12)
        self.assertGreater(res["lattice_latent_updated"], 0)
        self.assertGreater(res["lattice_action_updated"], 0)
        for name in (
            "actor.net.0.weight",
            "actor.net.12.weight",
            "critic.0.weight",
            "critic.12.weight",
        ):
            self.assertFalse(torch.equal(initial[name], s.policy.state_dict()[name]))
        s.step = 1
        s.history.append(res)
        config = {"options": vars(args)}
        record = deepcopy(s.record(config))
        verify_snapshot(record, config, s, lib, "cpu")
        copy = Session(lib, args, "cpu", record)
        self.assertEqual(
            len(copy.ppo.opt.actor.state), len(list(copy.policy.actor.parameters()))
        )
        self.assertEqual(
            len(copy.ppo.opt.critic.state), len(list(copy.policy.critic.parameters()))
        )
        self.assertTrue(isinstance(restore_policy(record["policy"]), DenseExpert))
        if device == "cpu":
            second = draw(s.policy, ex)
            for current in (s, copy):
                item = prepare(current.policy, second, **current.discount)
                current.update_windows(
                    current.ppo,
                    [item],
                    HeadExecution(current.policy, "cpu", 3),
                    current.lattice,
                    2,
                )
            torch.testing.assert_close(
                s.policy.state_dict(), copy.policy.state_dict(), rtol=0, atol=0
            )

    def test_two_independent_adam_states_and_resume(self):
        self.fit("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "Requires Metal")
    def test_mps_gradients_and_replay(self):
        self.fit("mps")
