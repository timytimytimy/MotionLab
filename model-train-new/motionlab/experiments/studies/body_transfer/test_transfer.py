"""Isolated checks for body transfer."""

import tempfile
import unittest
from pathlib import Path

import torch

from motionlab.body.physics import mj
from motionlab.body.subjects import Shape
from motionlab.evaluation import evaluate_set
from motionlab.experiments.settings import ROOT as PROJECT_ROOT
from motionlab.experiments.studies._shared.family import (
    option_statistics,
    pack_pairs,
    paired_returns,
    pool_rollouts,
    projected_update,
    subject_groups,
    training_batch,
)
from motionlab.experiments.studies.body_transfer.family_ppo import paired_summary
from motionlab.experiments.studies.body_transfer.family_study import verify_parent
from motionlab.models.latent import FamilyActor
from motionlab.models.policies import load_policy
from tests.test_family import synthetic

ROOT = PROJECT_ROOT


class Learning(unittest.TestCase):
    def test_transfer_log_probability_with_and_without_residual(self):
        torch.manual_seed(582)
        net = synthetic()
        h = len(net.body.base)
        dims = net.body.axes.shape[1] + net.body.response.shape[1]
        net.response_context = torch.nn.Parameter(torch.randn(8, 2))
        net.response_map = torch.nn.Parameter(torch.randn(h * 2, dims) * 1.0e-5)
        # Two on-policy samples per anatomy. Unique full-rank rows would let
        # the baseline interpolate every return and erase the policy signal.
        c = torch.randn(4, 4).repeat(2, 1)
        x = torch.randn(8, 358)
        for mode in ("options", "transfer"):
            actor = FamilyActor(
                net,
                mode,
                0.5,
                116,
                0.01,
                patterns=torch.tensor([[0.0, 0.0], [2.0, 1.0]]),
            )
            ctx = actor.context(c)
            signal = actor.sense(x, ctx)
            initial = actor.policy(signal[0])
            self.assertTrue(torch.equal(actor.decode(signal, initial), signal[1]))
            draw = torch.stack(
                (
                    torch.tensor([0.01, 0.35, 0.70, 0.90, 0.70, 0.01, 0.35, 0.35]),
                    torch.randn(8),
                ),
                -1,
            )
            token = actor.explore(initial, draw).detach()
            choice = token[:, :3].argmax(-1)
            self.assertEqual(choice.tolist(), [0, 1, 2, 2, 2, 0, 1, 1])
            current = torch.randn_like(initial)
            ratio, kl = option_statistics(actor, current, initial, token)
            law = torch.distributions
            old = law.Categorical(logits=initial[:, :3])
            new = law.Categorical(logits=current[:, :3])
            log = new.log_prob(choice) - old.log_prob(choice)
            ref = law.kl_divergence(old, new)
            if mode == "transfer":
                a = law.Normal(initial[:, 3:], 0.5)
                b = law.Normal(current[:, 3:], 0.5)
                change = b.log_prob(token[:, 3:]) - a.log_prob(token[:, 3:])
                log = log + change[torch.arange(len(x)), choice]
                ref = ref + (old.probs * law.kl_divergence(a, b)).sum(-1)
            torch.testing.assert_close(log, ratio)
            torch.testing.assert_close(ref, kl)
            stats = projected_update(actor, signal[0].detach(), token, torch.randn(8))
            self.assertGreater(stats["kl"], 0)
            self.assertLessEqual(stats["kl"], 0.08821)
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "policy.pt"
                actor.save(path, {"mujoco": mj.__version__})
                clone, _ = load_policy(path)
                torch.testing.assert_close(
                    actor.controller(c[1])(x[1]), clone.controller(c[1])(x[1])
                )

    def test_matched_review_rejects_mismatched_weights_and_held_leakage(self):
        student = synthetic()
        child = FamilyActor(student, "active", 0.1, 4, 0.01)
        verify_parent(student, child)
        with self.assertRaises(ValueError):
            verify_parent(synthetic(), child)
        cfg = {"conditions": ["310-1-1-1"]}
        for widths, seeds in (
            ([310], [1]),
            ([260, 260], [1]),
            ([260], [1, 1]),
            ([260], [0]),
        ):
            with self.assertRaises(ValueError):
                evaluate_set(
                    [], cfg, None, None, [(Shape(), widths)], seeds, 0.0015, held=True
                )
        rows = [
            {"policy": "student", "noise_seed": 0, "success": 1, "delta": 0},
            {"policy": "test", "noise_seed": 0, "success": 1, "delta": 0},
            {"policy": "test", "noise_seed": 1, "success": 1, "delta": 1},
            {"policy": "test", "noise_seed": 2, "success": 0, "delta": -1},
        ]
        report = paired_summary(rows)
        self.assertEqual(report["clean"]["trials"], 1)
        self.assertEqual(
            report["perturbed"],
            {"trials": 2, "student": 1, "ppo": 1, "gains": 1, "losses": 1},
        )

    def test_stance_and_anatomy_batches_preserve_pairs(self):
        labels = ["310-1-1-1", "230-1-1-1", "270-1.04-0.98-0.9"]
        default = (1.0, 1.0, 1.0)
        plan = subject_groups(labels, None, default, 6, True)
        self.assertEqual(
            plan, [(Shape(), [230, 310], 4), (Shape(1.04, 0.98, 0.9), [270], 2)]
        )
        for widths, count, all_subjects in (
            ([230], 6, True),
            (None, 4, True),
            ([270], 6, False),
        ):
            with self.assertRaises(ValueError):
                subject_groups(labels, widths, default, count, all_subjects)

        def group(n, val):
            lanes = torch.full((n,), val)
            return (
                (lanes, lanes, lanes),
                {
                    "returns": val,
                    "episodes": n,
                    "valid": n * 7,
                    "motor_samples": n * 2,
                    "motor_rms": val,
                    "mean_rms": val,
                },
                {"score": lanes},
            )

        data, report, outcome = pool_rollouts([group(4, 1.0), group(2, 2.0)])
        self.assertEqual(report["valid"], 42)
        self.assertAlmostEqual(report["returns"], 4 / 3)
        self.assertAlmostEqual(report["motor_rms"], 2**0.5)
        self.assertEqual(data[0].tolist(), [1.0] * 4 + [2.0] * 2)
        torch.testing.assert_close(data[0], outcome["score"])

    def test_pack_layout_preserves_partner_noise_and_exploration(self):
        def batch(ids):
            x = torch.tensor(ids).repeat(2).unsqueeze(-1)
            eps = torch.cat((torch.tensor(ids), -torch.tensor(ids)))
            return x, x + 10, eps.reshape(1, -1, 1), x.unsqueeze(0).repeat(3, 1, 1)

        x, c, eps, noise = pack_pairs([batch([1, 2]), batch([3])])
        self.assertEqual(x.flatten().tolist(), [1, 2, 3, 1, 2, 3])
        torch.testing.assert_close(c, x + 10)
        torch.testing.assert_close(eps[:, :3], -eps[:, 3:])
        torch.testing.assert_close(noise, x.unsqueeze(0).expand_as(noise))
        with self.assertRaises(ValueError):
            pack_pairs([])

    def test_random_stream_matches_across_precision_and_redraw_schedule(self):
        motor = FamilyActor(synthetic(), "active", 0.5, 4, 0.01)
        meta = {"period": 61, "block": 4}
        streams = [torch.Generator().manual_seed(7) for _ in range(3)]
        extra = torch.Generator().manual_seed(19)
        for i in range(3):
            batches = []
            for j, seed in enumerate(streams):
                motor.interval = 4 if j == 2 else 16
                x = torch.ones(3, 1, dtype=torch.float32 if j == 1 else torch.float64)
                batches.append(
                    training_batch(
                        x,
                        x,
                        3,
                        i,
                        meta,
                        motor,
                        seed,
                        0.001,
                        0.002,
                        extra if j == 2 else None,
                    )
                )
            for _, _, eps, noise in batches:
                self.assertTrue(torch.equal(batches[0][2][0], eps[0]))
                self.assertTrue(torch.equal(batches[0][3].float(), noise.float()))
                self.assertTrue(torch.equal(eps[:, :3], -eps[:, 3:]))
                self.assertTrue(torch.equal(noise[:, :3], noise[:, 3:]))
            self.assertFalse(torch.equal(batches[2][2][0], batches[2][2][1]))

    def test_network_modulation_learns_from_paired_rewards_and_roundtrips(self):
        torch.manual_seed(82)
        net = synthetic()
        h = len(net.body.base)
        latent = 2
        count = net.body.axes.shape[1] + net.body.response.shape[1]
        net.response_context = torch.nn.Parameter(torch.randn(8, latent))
        net.response_map = torch.nn.Parameter(torch.randn(latent * h, count) * 0.0005)
        cond = torch.tensor([[1.3, 1.0, 1.0, 1.0], [0.3, 1.0, 1.0, 1.0]]).repeat(2, 1)
        s = torch.randn(4, 358)
        for mode, local in (
            ("response", False),
            ("strength", False),
            ("blend", False),
            ("response", True),
            ("blend", True),
        ):
            actor = FamilyActor(net, mode, 0.5, 116, 0.01, local=local)
            signal = actor.sense(s, actor.context(cond))
            features = signal[0].detach()
            self.assertEqual(features.shape[1], 16 + int(local) * net.encoder.shape[1])
            if mode == "blend":
                # Undo the conditional branch only, retaining the shared feedback.
                _, _, _, base, error, code = signal
                off = torch.full((len(s), latent), -1 / latent**0.5)
                shared = net.respond(code, error, base, torch.zeros_like(off))[0]
                torch.testing.assert_close(actor.decode(signal, off), shared)
            baseline = signal[1].detach().clone()
            torch.testing.assert_close(
                actor.decode(signal, actor.policy(features)),
                baseline,
                atol=0.0,
                rtol=0.0,
            )
            action = torch.tensor([[0.5, 0.5], [0.5, 0.5], [-0.5, -0.5], [-0.5, -0.5]])
            returns = torch.tensor([1.0, -1.0, -1.0, 1.0])
            result = projected_update(actor, features, action, returns)
            self.assertLessEqual(result["kl"], 0.42**2 / 2 + 1.0e-6)
            self.assertGreater(result["kl"], 0.0)
            self.assertGreater(actor.policy(features)[0].mean().item(), 0.0)
            self.assertLess(actor.policy(features)[1].mean().item(), 0.0)
            if mode == "response":
                self.assertGreater(
                    float(
                        (
                            actor.decode(signal, actor.policy(features)).detach()
                            - baseline
                        )
                        .abs()
                        .max()
                    ),
                    0.0,
                )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "actor.pt"
                actor.save(path, {"mujoco": mj.__version__})
                clone, _ = load_policy(path)
                self.assertEqual(clone.local, local)
                a, b = clone.controller(cond[0]), actor.controller(cond[0])
                for state in s:
                    torch.testing.assert_close(a(state), b(state), atol=0.0, rtol=0.0)

    def test_paired_difference(self):
        x = torch.tensor([1.0, 10.0, 0.0, 10.0])
        torch.testing.assert_close(
            paired_returns(x), torch.tensor([0.5, 0.0, -0.5, 0.0])
        )
        torch.testing.assert_close(
            paired_returns(x + torch.tensor([2.0, 9.0, 2.0, 9.0])), paired_returns(x)
        )
        with self.assertRaises(ValueError):
            paired_returns(torch.zeros(3))


class EvaluationContract(unittest.TestCase):
    def test_shared_result(self):
        from motionlab.evaluation import result

        from . import family_study

        self.assertIs(family_study.result, result)
