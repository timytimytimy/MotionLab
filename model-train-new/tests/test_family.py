"""One-movement training, failure masks, conditional inputs and actual motor authority."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from conditioned_motor import (
    FamilyMotor,
    admitted,
    context_basis,
    hinge_features,
    measurements,
)
from deep_feedback import ResponsiveMotor, paired_excitations
from deep_search import return_error
from demonstrations import stand_state
from family_ppo import (
    FamilyActor,
    load_starts,
    option_statistics,
    pack_pairs,
    paired_returns,
    paired_summary,
    pool_rollouts,
    projected_update,
    subject_groups,
    training_batch,
)
from family_study import attach, evaluate_set, load_policy, subject, verify_parent
from muscle_batch import NativeWorld, credit
from physics import independent, mj, retarget
from subjects import Shape, build, neutral, standing

ROOT = Path(__file__).resolve().parents[1]


def synthetic():
    n = 354
    f = 8
    h = 5
    a = 31
    body = ResponsiveMotor(
        indices=torch.arange(4 + n),
        center=torch.zeros(4 + n),
        scale=torch.ones(4 + n),
        encoder=torch.zeros(4 + n, h),
        bias=torch.ones(h),
        base=torch.zeros(h, n),
        axes=torch.eye(n, a).flatten().expand(h, -1).clone() / h,
        response=torch.zeros(h, (4 + a) * a),
        forecast=torch.eye(h),
    )
    body.base.data.fill_(0.1)
    return FamilyMotor(
        body,
        torch.ones(4),
        torch.ones(4),
        torch.randn(4, f),
        torch.zeros(f),
        torch.randn(f + 4, 2),
        torch.randn(2 * (h + 1), 4 + 2 * n) * 0.0001,
        expected=torch.zeros(h, 4 + n),
        nominal=body.base.detach().clone(),
    )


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

    def test_centered_box_pairs_at_bounds(self):
        u = np.array([0.0, 0.4, 1.0, 0.5])
        Z = np.eye(4)
        command = paired_excitations(u, Z, 0.001, inward=True)
        self.assertTrue(((0.0 <= command) & (command <= 1.0)).all())
        np.testing.assert_allclose(command[:4] - command[4:], 0.002 * Z.T, atol=1e-15)
        u[:] = 0.5
        np.testing.assert_array_equal(
            paired_excitations(u, Z, 0.001),
            paired_excitations(u, Z, 0.001, inward=True),
        )

    def test_return_is_a_future_error_loss_only(self):
        q = np.deg2rad(np.array([5.0, 0.0]))
        v = q / 0.12
        np.testing.assert_allclose(return_error(q, v, 400, 400, 12), [2.0, 0.0])
        np.testing.assert_allclose(return_error(q, -v, 400, 400, 12), 0.0)
        np.testing.assert_allclose(return_error(q, v, 340, 400, 12), 0.0)

    def test_continuous_condition_encoder_preserves_origin(self):
        x = torch.tensor(
            [
                [-0.8, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.6, 0.0, 0.0, 0.0],
                [0.6, 1.0, -0.4, 1.0],
            ],
            dtype=torch.float64,
        )
        f = hinge_features(x, torch.linspace(-2.0, 2.0, 25, dtype=x.dtype))
        self.assertFalse(f[1].count_nonzero())
        u, r = context_basis(f)
        self.assertEqual(u.shape[-1], 3)
        torch.testing.assert_close(f @ u @ r @ x, x)

    @torch.no_grad()
    def test_actor_zero_roundtrip_and_causal_batch(self):
        torch.manual_seed(14)
        net = synthetic()
        s = torch.randn(3, 358)
        c = torch.randn(3, 4)
        action, mem = net(s, net.encode(c))
        ctrls = [net.controller(k) for k in c]
        torch.testing.assert_close(
            action, torch.stack([fn(x) for fn, x in zip(ctrls, s, strict=True)])
        )
        torch.testing.assert_close(
            net(-s, net.encode(c), mem)[0],
            torch.stack([fn(-x) for fn, x in zip(ctrls, s, strict=True)]),
        )
        for mode in ("gain", "active"):
            agent = FamilyActor(net, mode, 0.1, 4, 0.01)
            signal = agent.sense(s, agent.context(c))
            torch.testing.assert_close(
                action,
                agent.decode(signal, agent.policy(signal[0])),
                atol=0.0,
                rtol=0.0,
            )
            changed = agent.decode(signal, torch.ones(3, 31) * 0.1)
            if mode == "gain":
                torch.testing.assert_close(changed, action, rtol=0.0, atol=0.0)
            else:
                self.assertGreater(float((changed - action).abs().max()), 0.0001)
            with tempfile.TemporaryDirectory() as directory:
                p = Path(directory) / "net.pt"
                agent.save(p, {"mujoco": mj.__version__})
                model, _ = load_policy(p)
                torch.testing.assert_close(model.controller(c[1])(s[1]), action[1])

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

    def test_prefix_only_in_training_and_home(self):
        v = torch.zeros((100, 5, 12))
        v[:, :, 8:11] = 1.0
        v[20, :, 2] = 403.0
        v[20, :, 4:6] = 70.0
        v[20, :, 6:8] = -1.0
        v[20, 1, 6] = 0.2
        v[32, 2, 10] = 0.0
        v[45, 3, 8] = -0.001
        v[97, 4, 4] = 5.0
        r = credit(v, 400.0)
        self.assertEqual(r["hit"].tolist(), [True, False, False, False, False])
        self.assertEqual(r["valid"].tolist(), [100, 100, 32, 45, 100])
        v[46:, 2:4] = 12345.0
        torch.testing.assert_close(credit(v, 400.0)["score"], r["score"])


class Physical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = build()

    def test_shape_changes_skeleton_not_force_limits(self):
        m = self.m
        m2 = build(Shape(1.04, 0.98, 0.9))
        for k in (
            "jnt_range",
            "eq_data",
            "geom_friction",
            "actuator_gainprm",
            "actuator_biasprm",
            "actuator_dynprm",
            "actuator_ctrlrange",
        ):
            np.testing.assert_array_equal(getattr(m, k), getattr(m2, k))
        a, b = [measurements(mm, mm.qpos0) for mm in (m, m2)]
        self.assertTrue(b[1] > a[1] and b[2] < a[2] and b[3] < a[3])
        self.assertNotAlmostEqual(float(m.body_mass.sum()), float(m2.body_mass.sum()))
        np.testing.assert_allclose(
            neutral(m) / m.actuator_lengthrange[:, 0],
            neutral(m2) / m2.actuator_lengthrange[:, 0],
            rtol=1e-10,
            atol=1e-10,
        )
        with self.assertRaises(ValueError):
            Shape(1.0, 0.0, 1.0)

    @unittest.skipUnless(
        (ROOT / "runs/web-source/web-40.npz").is_file(), "Web motion unavailable"
    )
    def test_reset_reproduces_entire_ik_and_subject_metadata(self):
        m = self.m
        web = ROOT / "runs/web-source"
        init = standing(m, web, 270)
        full = retarget(m, web, 60, width=0.27)
        np.testing.assert_array_equal(init["stand"], full["qpos"][0])
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            x = attach(m, p, init, Shape(), 270)
            cached, c = load_starts(
                m, web, [270], Shape(), "cpu", torch.float64, p / "starts"
            )
            np.testing.assert_array_equal(x, cached[0].numpy())
            row, fields = load_starts(
                m, web, [270], Shape(), "cpu", torch.float32, p / "starts"
            )
            torch.testing.assert_close(cached.float(), row)
            torch.testing.assert_close(c, fields)
            (cache,) = (p / "starts").glob("*.npz")
            np.savez(cache, initial=cached.numpy(), digest="bad")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                load_starts(m, web, [270], Shape(), "cpu", torch.float64, p / "starts")
            _, same, info = subject(p, {Shape(): m})
            np.testing.assert_array_equal(x, same)
            self.assertEqual(info["key"], "270-1-1-1")
            with self.assertRaises(ValueError):
                attach(m, p, init, Shape(), 310)

    @unittest.skipUnless(
        (ROOT / "runs/family/width270/serial.npz").is_file(),
        "Local physical example unavailable",
    )
    def test_admission_and_native_batch_per_world(self):
        p = ROOT / "runs/family"
        m = self.m
        with np.load(p / "width270/serial.npz") as f:
            trial = dict(f)
        _, _, u = admitted(m, trial, 400, 4)
        self.assertEqual(u.shape, (116, 354))
        failed = dict(trial)
        failed["loads"] = trial["loads"].copy()
        failed["loads"][240, 1, 0] = 0.0
        with self.assertRaises(ValueError):
            admitted(m, failed, 400, 4)
        initial = [trial["states"][0]]
        with np.load(p / "width250/initial.npz") as f:
            initial.append(stand_state(m, f))
        world = NativeWorld(m, 2, 2)
        self.addCleanup(world.close)
        start = np.stack(initial)
        world.start(start)
        command = torch.as_tensor(np.stack((u[0], initial[1][-354:])))
        state, metrics = world.step(command)
        np.testing.assert_allclose(state[0], trial["states"][1], atol=1e-9, rtol=0)
        np.testing.assert_allclose(
            metrics[0, :4], trial["metrics"][0, :4], atol=1e-8, rtol=0
        )
        self.assertLess(abs(float(metrics[1, 1])), 1.0)
        self.assertAlmostEqual(float(metrics[0, 10]), trial["loads"][0, :, :2].min(), 6)
        ids = independent(m)
        d = mj.MjData(m)
        mj.mj_setState(m, d, np.r_[0.0, initial[0]], mj.mjtState.mjSTATE_FULLPHYSICS)
        mj.mj_forward(m, d)
        d.ctrl[:] = u[0]
        margins = []
        lo, hi = m.jnt_range[ids].T
        for _ in range(5):
            mj.mj_step(m, d)
            q = d.qpos[m.jnt_qposadr[ids]]
            margins.append(np.minimum(q - lo, hi - q).min())
        self.assertAlmostEqual(world.pool.margin[0], min(margins), 12)
        world.start(start)
        again = world.step(command)
        torch.testing.assert_close(again[1], metrics, rtol=0.0, atol=0.0)


if __name__ == "__main__":
    unittest.main()
