"""Muscle and joint token identities, causality, BC, correction, PPO and native sensors."""

import io
import unittest
from dataclasses import replace

import numpy as np
import torch

from motionlab.body.token_layout import BodyLayout
from motionlab.body.token_sensors import BodySensors
from motionlab.body.physics import mj, model
from motionlab.models.body_transformer import BodyActorCritic, BodyTransformer
from motionlab.training.sequences import fit_step, predict
from motionlab.training.recurrent_ppo import RecurrentPPO


def restore(model):
    buf = io.BytesIO()
    torch.save(model.record(), buf)
    buf.seek(0)
    return type(model).restore(torch.load(buf, map_location="cpu", weights_only=True))


def synthetic():
    return BodyLayout(
        (
            ("side:r", "muscle:soleus"),
            ("side:l", "muscle:soleus"),
            ("side:r", "muscle:vastus"),
        ),
        (("side:r", "joint:knee"), ("side:l", "joint:knee")),
        ((-0.2, 2.0), (-0.2, 2.0)),
        tuple(range(20)),
    )


class BodyAttention(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(728)
        self.a = BodyTransformer(
            synthetic(),
            rich=False,
            width=16,
            heads=2,
            depth=1,
            decoder_depth=1,
            max_frames=4,
        )
        self.x = torch.randn(11, 2, 20)
        self.u = torch.rand(11, 2, 3)
        self.c = torch.randn(2, 6)
        self.ctx = self.a.context(self.c, self.x[0])

    @torch.no_grad()
    def test_live_action_lag_reset_five_samples_and_replay(self):
        cache = None
        means, executed, summaries = [], [], []
        for x, noise in zip(self.x, self.u, strict=True):
            y, u, cache, h = self.a.advance(x, self.ctx, cache, 3 * (noise - 0.5))
            self.assertEqual(len(cache.frames), 4)
            means.append(y)
            executed.append(u)
            summaries.append(h)
        u = torch.stack(executed)
        expected = torch.stack(means)
        actual, h = self.a.sequence(self.x, self.ctx, executed=u)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(h, torch.stack(summaries))
        for i, j in [(0, 1), (1, 6), (5, 9), (9, 11)]:
            pred, _ = self.a.replay_window(self.x, self.ctx, u, i, j)
            torch.testing.assert_close(actual[i:j], pred)
        first, _ = self.a(self.x[0], self.ctx)
        torch.testing.assert_close(first, expected[0])
        # A changed command first enters the next frame. The physical state
        # is held fixed in this test, isolating the history encoding itself.
        changed = u.clone()
        changed[2] = 1 - u[2]
        out, _ = self.a.sequence(self.x, self.ctx, executed=changed)
        torch.testing.assert_close(out[:3], actual[:3], atol=0, rtol=0)
        self.assertGreater(float((out[3:8] - actual[3:8]).abs().max()), 1.0e-6)
        torch.testing.assert_close(out[8:], actual[8:], atol=0, rtol=0)
        x = self.x.clone()
        x[3:, 0] += 100.0
        out, _ = self.a.sequence(x, self.ctx, executed=u)
        torch.testing.assert_close(out[:3], actual[:3], atol=0, rtol=0)
        torch.testing.assert_close(out[:, 1], actual[:, 1])
        out, _ = restore(self.a).sequence(self.x, self.ctx, executed=u)
        torch.testing.assert_close(out, actual, atol=0, rtol=0)

    @torch.no_grad()
    def test_action_ablation_and_no_semantic_slot_swaps(self):
        rec = self.a.record()
        rec["config"]["use_action"] = False
        b = BodyTransformer.restore(rec)
        m, _ = b.sequence(self.x, self.ctx, executed=self.u)
        k, _ = b.sequence(self.x, self.ctx, executed=1 - self.u)
        torch.testing.assert_close(m, k, atol=0, rtol=0)
        rec["state"]["index"] = rec["state"]["index"].flip(0)
        with self.assertRaises(ValueError):
            BodyTransformer.restore(rec)
        with self.assertRaises(ValueError):
            replace(synthetic(), muscles=(synthetic().muscles[0],) * 3)

    def test_bc_and_correction_have_same_trainable_actor(self):
        mask = torch.ones(self.u.shape[:2], dtype=torch.bool)
        batch = (self.x, self.x[0], self.c, self.u, mask)
        opt = torch.optim.Adam(self.a.parameters(), lr=1e-4)
        for sample in (batch, (*batch[:3], 1 - self.u, mask, self.u)):
            before = self.a.tokens.identity.weight.detach().clone()
            loss = fit_step(self.a, opt, sample)
            self.assertTrue(torch.isfinite(loss))
            self.assertFalse(torch.equal(before, self.a.tokens.identity.weight))
            self.assertTrue(
                all(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in self.a.parameters()
                )
            )
        # Changing a correction label must never change the input command.
        with torch.no_grad():
            torch.testing.assert_close(predict(self.a, batch), predict(self.a, sample))

    def test_clipped_gaussian_and_value_share_encoder(self):
        net = BodyActorCritic(self.a, value_depth=1, sigma=0.2)
        history = None
        raw, applied, means, values = [], [], [], []
        with torch.no_grad():
            for state, white in zip(self.x, torch.randn_like(self.u) * 4, strict=True):
                p, z, history = net.advance(state, self.ctx, history, white=white)
                raw.append(z)
                means.append(p.mean)
                values.append(p.value)
                applied.append(history.issued)
        u = torch.stack(applied)
        z = torch.stack(raw)
        self.assertFalse(torch.equal(u, z))
        torch.testing.assert_close(u, z.clamp(0, 1))
        out = net(self.x, self.ctx, executed=u)
        torch.testing.assert_close(out.mean, torch.stack(means))
        torch.testing.assert_close(out.value, torch.stack(values))
        self.assertTrue((out.std > 0).all())
        torch.testing.assert_close(
            out.mean, self.a.sequence(self.x, self.ctx, executed=u)[0]
        )
        likelihood = out.distribution().log_prob(z)
        self.assertEqual(likelihood.shape, (11, 2))
        loss = -likelihood.mean() + out.value.square().mean()
        loss.backward()
        for name, p in net.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        with torch.no_grad():
            other = restore(net)(self.x, self.ctx, executed=u, start=6, stop=9)
            for x, y in zip(other, out, strict=True):
                torch.testing.assert_close(x, y[6:9])

    def test_existing_ppo_uses_same_body_actor(self):
        mask = torch.ones(self.u.shape[:2])
        done = torch.zeros_like(mask, dtype=torch.bool)
        done[-1] = True
        white = torch.randn_like(self.u)
        sigma = 0.03
        with torch.no_grad():
            memory = None
            means, applied = [], []
            for obs, eps in zip(self.x, white, strict=True):
                m, cmd, memory, _ = self.a.advance(obs, self.ctx, memory, eps * sigma)
                means.append(m)
                applied.append(cmd)
        learner = RecurrentPPO(self.a, self.x.shape[-1], lr=1e-6, epochs=1, horizon=5)
        result = learner.update(
            self.x,
            self.c,
            self.x,
            torch.stack(means),
            white,
            sigma,
            mask,
            done,
            torch.randn_like(mask),
            executed=torch.stack(applied),
        )
        self.assertEqual(result["epochs_accepted"], 1)
        self.assertLessEqual(result["kl"], 0.025)


class PhysicalVocabulary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = model()
        cls.s = BodySensors(cls.m)

    def test_muscle_pairing_and_layout(self):
        m, s = self.m, self.s
        self.assertEqual(len(s.layout.joints), 31)
        self.assertEqual(len(s.layout.muscles), 354)
        right, left = (
            {x[1] for x in s.layout.muscles if x[0] == "side:" + side}
            for side in ("r", "l")
        )
        self.assertEqual(right, left)
        self.assertEqual(len(right), 177)
        for pair in [("DELT1", "DELT1_left"), ("soleus_r", "soleus_l")]:
            a, b = [s.layout.muscles[m.actuator(k).id] for k in pair]
            self.assertEqual(a[0], "side:r")
            self.assertEqual(b[0], "side:l")
            self.assertEqual(a[1:], b[1:])

    def test_full_physical_observation_and_354_queries(self):
        m, s = self.m, self.s
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        d = mj.MjData(m)
        d.act[:] = 0.15
        mj.mj_forward(m, d)
        x = np.r_[d.qpos, d.qvel, d.act]
        y = s.observe(x)
        np.testing.assert_equal(y[:429], x[s.ids])
        np.testing.assert_allclose(
            y[429 : 429 + 3 * m.nu].reshape(-1, 3)[:, 2],
            -d.actuator_force / m.actuator_gainprm[:, 2],
        )
        np.testing.assert_equal(y[-22], d.subtree_com[1, 2])
        self.assertEqual(len(s.condition(x)), 47)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            actor = BodyTransformer(s.layout)
            self.assertEqual(actor.tokens.count, 406)
            state = torch.tensor(y)[None]
            ctx = actor.context(torch.tensor(s.condition(x))[None], state)
            full = BodyActorCritic(actor)
            policy, u, h = full.advance(state, ctx)
            self.assertEqual(u.shape, (1, 354))
            self.assertEqual(policy.value.shape, (1,))
            self.assertTrue(((u >= 0) & (u <= 1)).all())
            self.assertTrue(torch.isfinite(policy.std).all())
            self.assertTrue(torch.isfinite(policy.value).all())
            d.ctrl[:] = h.issued.numpy()[0]
            mj.mj_step(m, d, nstep=20)
            x2 = np.r_[d.qpos, d.qvel, d.act]
            next_state = torch.tensor(s.observe(x2))[None]
            np.testing.assert_array_equal(x2, np.r_[d.qpos, d.qvel, d.act])
            self.assertAlmostEqual(d.time, 0.04)
            p, _, _ = full.advance(next_state, ctx, h)
            self.assertTrue(torch.isfinite(p.mean).all())
            with self.assertRaises(ValueError):
                actor.select(torch.tensor(x)[None])
