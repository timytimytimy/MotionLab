import unittest
import numpy as np
import torch
from motionlab.models.body_transformer import BodyActorCritic, BodyTransformer
from motionlab.training.phase_mix import PhaseMix
from tests.test_body_transformer import synthetic, restore


class Tracking(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(91)
        self.ac = BodyActorCritic(
            BodyTransformer(
                synthetic(),
                rich=False,
                width=16,
                heads=2,
                depth=1,
                decoder_depth=1,
                max_frames=4,
                target_shape=(10, 12),
            ),
            value_depth=1,
        )
        self.actor = self.ac.actor
        self.x = torch.randn(8, 2, 20)
        self.x[:, :, 2] = 1
        self.base = self.actor.context(torch.randn(2, 6), self.x[0])
        self.goal = torch.randn(8, 2, 10, 12)
        self.peak = torch.full((2, 1), 0.35)

    @torch.no_grad()
    def test_tracking_replay_and_goal_causality(self):
        a = self.actor
        memory = None
        out = []
        issued = []
        for x, g in zip(self.x, self.goal, strict=True):
            policy, _, memory = self.ac.advance(
                x,
                a.tracking(self.base, g, peak=self.peak),
                memory,
                white=torch.randn(2, 3),
            )
            out.append(policy.mean)
            issued.append(memory.issued)
            torch.testing.assert_close(memory.peak, self.peak)
        u = torch.stack(issued)
        prior = a.tracking(self.base, self.goal, peak=self.peak)
        check = restore(self.ac)
        mean = check(self.x, prior, executed=u, start=3, stop=7).mean
        torch.testing.assert_close(mean, torch.stack(out)[3:7], atol=1e-6, rtol=1e-6)
        diff = self.goal.clone()
        diff[5:] *= -1
        u[5:] = 0
        alt = check(
            self.x,
            a.tracking(self.base, diff, peak=self.peak),
            executed=u,
            start=3,
            stop=7,
        ).mean
        self.assertTrue(torch.equal(alt[:2], mean[:2]))
        self.assertFalse(torch.equal(alt[2], mean[2]))
        with self.assertRaisesRegex(ValueError, "target"):
            self.ac.advance(self.x[0], self.base)

    def test_mix(self):
        mix = PhaseMix()
        g = np.random.default_rng(79)
        np.testing.assert_array_equal(np.bincount(mix.draw(g, 20)), [4, 4, 5, 5, 2])
        mix.observe(np.arange(5), [0, 0, 1, 0, 0])
        self.assertGreater(mix.probabilities()[2], 0.25)
        self.assertTrue((mix.probabilities() >= np.asarray(mix.base) / 2).all())
        np.testing.assert_array_equal(
            PhaseMix.restore(mix.state()).probabilities(), mix.probabilities()
        )

    def test_partial_duration_raw_sample_and_joint_update(self):
        from motionlab.training.actor_critic import Sequence, TrackingPPO
        from motionlab.training.online import gae
        from motionlab.tasks.tracking import transition, Match

        live = torch.tensor([True, True])
        failed = torch.zeros((4, 2), dtype=torch.bool)
        failed[1, 0] = True
        score = Match(torch.ones(2), torch.ones(2), torch.ones(2))
        r, d, t = transition(live, failed, torch.tensor([False, False]), score)
        self.assertEqual(
            (r.tolist(), d.tolist(), t.tolist()),
            ([-1.0, 1.0], [0.5, 1.0], [True, False]),
        )
        r2, d2, t2 = transition(
            live & ~t, ~torch.ones_like(failed), torch.zeros_like(live), score
        )
        self.assertEqual(
            (r2.tolist(), d2.tolist(), t2.tolist()),
            ([0.0, 1.0], [0.0, 1.0], [False, False]),
        )
        duration = torch.stack([d, d2])
        reward = torch.stack([r, r2])
        terminal = torch.stack([t, t2])
        boot = torch.tensor([90.0, 1.0])
        advantages = gae(reward, torch.zeros_like(reward), duration, terminal, boot)
        self.assertEqual(advantages[0, 0], -1.0)
        self.assertEqual(advantages[1, 0], 0.0)
        self.assertAlmostEqual(advantages[1, 1].item(), 1.995, places=5)
        with torch.no_grad():
            means = []
            stds = []
            raw = []
            values = []
            actions = []
            memory = None
            x = self.x[:2]
            self.ac.log_sigma.fill_(-0.6)
            for t in range(2):
                out, z, memory = self.ac.advance(
                    x[t],
                    self.actor.tracking(self.base, self.goal[t]),
                    memory,
                    white=torch.tensor([[2.0, -2.0, 1.0], [0.1, -0.3, 0.4]]),
                )
                means.append(out.mean)
                stds.append(out.std)
                raw.append(z)
                values.append(out.value)
                actions.append(memory.issued)
            b = Sequence(
                x,
                self.actor.tracking(self.base, self.goal[:2]),
                torch.stack(actions),
                torch.stack(raw),
                torch.stack(means),
                torch.stack(stds),
                torch.stack(values),
                reward,
                duration,
                terminal,
                boot,
            )
            self.assertFalse(torch.equal(b.issued, b.raw))
            initial = dict((k, p.clone()) for k, p in self.ac.named_parameters())
        info = TrackingPPO(self.ac, lr=1e-5).update(b)
        self.assertEqual(info["decisions"], 3)
        self.assertEqual(info["bootstrap_count"], 1)
        self.assertGreater(info["accepted"], 0)
        self.assertLessEqual(info["joint_kl"], 0.025)
        self.assertLess(info["replay_error"], 0.001)
        changed = [
            k for k, p in self.ac.named_parameters() if not torch.equal(p, initial[k])
        ]
        for key in (
            "actor.tokens",
            "actor.goal",
            "actor.encoder",
            "actor.decoder",
            "actor.excitation",
            "value",
            "noise",
            "log_sigma",
        ):
            self.assertTrue(any(k.startswith(key) for k in changed), key)
        b.issued = b.raw
        with self.assertRaisesRegex(ValueError, "bounded"):
            b.targets()

    def test_tracking_reward_cannot_wait_out_the_reference(self):
        from motionlab.tasks.tracking import Sample, compare, lumbar_vector
        from scipy.spatial.transform import Rotation

        base = torch.zeros(2, 8, 3)

        def sample(x, peak):
            return Sample(
                x, torch.zeros_like(base), x[:, 0], x[:, 0] * 0, torch.full((2,), peak)
            )

        delta = base.clone()
        delta[:, :4, 2] = -0.01
        start = sample(base, 0.0)
        goal = sample(delta, 0.01)
        perfect = compare(start, goal, start, goal)
        idle = compare(start, start, start, goal)
        wrong = compare(start, sample(-delta, 0.0), start, goal)
        self.assertEqual(perfect.reward.tolist(), [1.0, 1.0])
        self.assertTrue((idle.reward <= 0).all())
        self.assertTrue((wrong.reward < idle.reward).all())
        finish = sample(base, 0.40)
        self.assertTrue((compare(start, start, finish, finish).reward < 1e-6).all())
        self.assertTrue((compare(finish, finish, finish, finish).reward == 1).all())
        actual = torch.from_numpy(
            Rotation.from_euler("zyx", [[4, 3, 2], [0, 1, 0]], degrees=True).as_matrix()
        )
        vectors = lumbar_vector(actual, torch.eye(3, dtype=actual.dtype))
        np.testing.assert_allclose(
            vectors, Rotation.from_matrix(actual.numpy()).as_rotvec(), atol=1e-10
        )

    def test_muscle_feedback_only_enters_through_encoder(self):
        a = self.actor
        states = self.x.clone()
        states[..., -3:] = torch.rand(8, 2, 3) * 0.8 + 0.1
        states.requires_grad_()
        ctx = a.tracking(self.base, self.goal)
        actions = torch.zeros(8, 2, 3)
        pred = self.ac(states, ctx, executed=actions)
        pred.mean.sum().backward()
        self.assertGreater(states.grad[..., -3:].abs().sum().item(), 0)
        self.assertGreater(a.tokens.muscle[0].weight.grad.norm().item(), 0)
        # A constant motor head must give a constant output, even for
        # different measured activations, in both online and replay paths.
        with torch.no_grad():
            a.excitation.weight.zero_()
            a.excitation.bias.fill_(-0.7)
            expected = torch.full_like(actions, -0.7).sigmoid()
            online = a.advance(states[0], a.tracking(self.base, self.goal[0]))[0]
            replay = self.ac(states, ctx, executed=actions).mean
            torch.testing.assert_close(online, expected[0])
            torch.testing.assert_close(replay, expected)

    def test_tracking_keeps_original_actor_initialization(self):
        from types import SimpleNamespace
        from motionlab.experiments.tracking import Library

        lib = SimpleNamespace(
            layout=synthetic(), clips=[SimpleNamespace(condition=np.zeros(6))]
        )
        opts = SimpleNamespace(seed=7, device="native", sigma=0.02)
        actor = Library.fresh(lib, opts).actor
        torch.random.default_generator.manual_seed(opts.seed)
        original = BodyTransformer(lib.layout, rich=False, max_frames=8)
        current = {
            k: p for k, p in actor.named_parameters() if not k.startswith("goal")
        }
        torch.testing.assert_close(
            current, dict(original.named_parameters()), atol=0, rtol=0
        )

    def test_tracking_options_exclude_retired_head(self):
        import argparse
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from motionlab.experiments.tracking import arguments, settings

        parser = argparse.ArgumentParser()
        arguments(parser)
        self.assertNotIn("activation-input", parser.format_help())
        with TemporaryDirectory() as tmp:
            opts = parser.parse_args(["library", tmp, "--updates", "2"])
            options = vars(settings(opts))
            self.assertNotIn("activation_input", options)
            opts.resume = True
            path = Path(tmp) / "config.json"
            options["activation_input"] = False
            path.write_text(json.dumps({"options": options}))
            self.assertEqual(vars(settings(opts)), options)
            options["activation_input"] = True
            path.write_text(json.dumps({"options": options}))
            with self.assertRaisesRegex(ValueError, "retired"):
                settings(opts)

    def test_simultaneous_first_limit_report(self):
        from types import SimpleNamespace
        from motionlab.evaluation.phase_starts import first_limits

        m = SimpleNamespace(joint=lambda i: SimpleNamespace(name=("right", "left")[i]))
        mrg = np.array([[0.2, 0.2], [0.1, 0.2], [-0.01, -0.02], [-0.03, -0.05]])
        y = first_limits(m, [0, 1], mrg, 30)
        self.assertEqual((y["first_limit_ms"], y["simultaneous"]), (36, "right|left"))
        self.assertEqual((y["worst_joint"], y["max_excess_deg"]), ("left", 0.05))
