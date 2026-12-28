"""The rollout and the likelihood must match even for changed frames and scales."""

import unittest
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import torch
from torch.distributions import MultivariateNormal, kl_divergence

from motionlab.experiments.studies._shared.exploration import RHO, policy_stats
from motionlab.experiments.studies._shared.mix_plan import (
    BASE,
    FEATURES,
    FULL,
    RECIPES,
    STRETCH,
)
from motionlab.experiments.studies._shared.network import Agent, N
from motionlab.experiments.studies._shared.recipe import (
    MixNoise,
    PulseNoise,
    directions,
    trace_scale,
)


class RecipeTests(unittest.TestCase):
    def test_one_at_a_time(self):
        self.assertFalse(any(asdict(BASE).values()))
        self.assertTrue(all(asdict(FULL).values()))
        self.assertEqual(
            set(RECIPES), {"base", "full", "pulse"} | {"no_" + k for k in FEATURES}
        )
        self.assertEqual(RECIPES["pulse"], FULL)
        for name in FEATURES:
            row = asdict(RECIPES["no_" + name])
            self.assertEqual([k for k, enabled in row.items() if not enabled], [name])

    def test_exact_conditional_gaussian(self):
        torch.manual_seed(11)
        frame = torch.linalg.qr(torch.randn(4, N, 31, dtype=torch.float64)).Q
        net = Agent(frame[0]).double()
        mu = torch.rand(4, N, dtype=torch.float64, requires_grad=True)
        old = mu.detach() + torch.randn_like(mu) * 1e-5
        std = net.sigmas().detach() * torch.tensor([1.002, 0.993])
        scale = torch.tensor([0.2, 0.4, 0.5, 0.3], dtype=mu.dtype)[:, None]
        rho = torch.tensor([0.0, 0.0, RHO, 0.0], dtype=mu.dtype)[:, None]
        axis = torch.nn.functional.normalize(torch.randn_like(mu), dim=1)
        raw = old + torch.randn_like(mu) * scale * 0.003
        d = {
            "mu": old,
            "raw": raw,
            "width": 2,
            "frames": frame,
            "rho": rho,
            "innovation_scale": scale,
            "pair_axis": axis,
            "pair_stretch": STRETCH,
        }
        ratio, kl, entropy = policy_stats(net, d, std, mu)

        def direct(center, sigmas):
            cov = torch.eye(N, dtype=mu.dtype) * sigmas[0] ** 2 + (
                sigmas[1] ** 2 - sigmas[0] ** 2
            ) * (frame @ frame.transpose(1, 2))
            t = torch.eye(N, dtype=mu.dtype) + (STRETCH - 1) * axis.unsqueeze(
                2
            ) * axis.unsqueeze(1)
            cov = t @ cov @ t.transpose(1, 2)
            return MultivariateNormal(
                center + rho * (raw - center).roll(2, 0),
                cov * ((1 - rho**2) * scale**2)[:, :, None],
            )

        earlier, later = direct(old, std), direct(mu, net.sigmas())
        torch.testing.assert_close(
            ratio.log(), later.log_prob(raw) - earlier.log_prob(raw)
        )
        torch.testing.assert_close(kl, kl_divergence(earlier, later))
        torch.testing.assert_close(entropy, later.entropy().mean() / N)
        pulse = torch.randn_like(raw).sign() * 0.01
        shifted = policy_stats(net, d | {"raw": raw + pulse, "pulse": pulse}, std, mu)
        for a, b in zip(shifted, (ratio, kl, entropy)):
            torch.testing.assert_close(a, b)
        ratio[2].backward()
        self.assertGreater(mu.grad[0].abs().sum(), 0)
        self.assertEqual(mu.grad[1].abs().sum(), 0)

    def test_covariance_and_sampling_at_reset(self):
        m = SimpleNamespace(nu=N)
        names = {}

        def actuator(name):
            return SimpleNamespace(id=names.setdefault(name, len(names)))

        m.actuator = actuator
        frame = torch.eye(N, 31)
        net = Agent(frame)
        axis = directions(m)
        scale = trace_scale(net, None, axis)
        a, b = net.sigmas().square()
        cov = torch.eye(N) * a + (b - a) * (frame @ frame.T)
        t = torch.eye(N) + (STRETCH - 1) * axis.unsqueeze(2) * axis.unsqueeze(1)
        new = t @ cov @ t.transpose(1, 2) * scale[:, :, None].square()
        for row in new:
            torch.testing.assert_close(row.trace(), cov.trace())
        self.assertLess(new[0, names["vasint_r"], names["bfsh_r"]], 0)
        self.assertGreater(new[1, names["vasint_r"], names["glmax1_r"]], 0)
        env = SimpleNamespace(
            age=np.zeros(2, int),
            peak=np.array([0.0, 60.0]),
            goal=np.array([60.0, 60.0]),
        )
        mix = MixNoise(m, RECIPES["no_dynamic"], 4, 2)
        rng = torch.Generator().manual_seed(5)
        mu = torch.zeros(2, N)
        prev, rho, _ = mix.sample(net, env, mu, rng, None)
        env.age[0] = 1
        _, rho, _ = mix.sample(net, env, mu, rng, prev)
        self.assertEqual(rho[1], 0)
        self.assertAlmostEqual(float(rho[0]), RHO)
        d = {}
        mix.finish(d)
        self.assertEqual(d["pair_axis"].shape, (4, N))
        self.assertLess(d["innovation_scale"][0], d["innovation_scale"][1])
        self.assertFalse(mix.scales or mix.axes)

    def test_pulse_persists_only_within_a_window(self):
        names = {}
        m = SimpleNamespace(
            nu=N,
            actuator=lambda name: SimpleNamespace(
                id=names.setdefault(name, len(names))
            ),
        )
        n = 40
        env = SimpleNamespace(
            age=np.zeros(n, int), peak=np.full(n, 60.0), goal=np.full(n, 60.0)
        )
        mix = PulseNoise(m, RECIPES["no_dynamic"], 4, n)
        net = Agent(torch.eye(N, 31))
        rng = torch.Generator().manual_seed(5)
        mu = torch.zeros(n, N)
        for age in (0, 1, 2, 3, 4, 5):
            env.age.fill(age)
            mix.sample(net, env, mu, rng, None)
        d = {}
        mix.finish(d)
        pulse = d["pulse"].view(6, n, N)
        self.assertGreater(pulse[0].abs().sum(), 0)
        torch.testing.assert_close(pulse[:5], pulse[0].expand(5, -1, -1))
        self.assertFalse(torch.equal(pulse[4], pulse[5]))
        self.assertFalse(mix.offsets)

    def test_aggregation_rejects_missing_arm_or_silent_pulse(self):
        import tempfile
        from pathlib import Path

        from motionlab.experiments.studies._shared.mix_plan import SEEDS
        from motionlab.experiments.studies.ablation.mix_eval import write_audit

        rows = [
            dict(
                arm=k,
                seed=seed,
                **asdict(cfg),
                pulse=k == "pulse",
                pulse_steps=int(k == "pulse"),
                turns_stand=0,
                stand_turns_ended_early=0,
                stand_turns_observed_200ms=0,
                anticipation_total=1 if cfg.early else None,
                correction_total=-1 if cfg.correction else None,
                expert_total=0 if cfg.expert else None,
            )
            for k, cfg in RECIPES.items()
            for seed in SEEDS
        ]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            with self.assertRaises(ValueError):
                write_audit(out, rows[:-1])
            write_audit(out, rows)
            next(r for r in rows if r["pulse"])["pulse_steps"] = 0
            with self.assertRaises(ValueError):
                write_audit(out, rows)
