"""Cross-body sampling, substep evidence, and low-level PPO invariants."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from test_family import synthetic

from conditioned_motor import extend_conditions
from family_cohort import (
    BANDS,
    evaluation,
    labels,
    original,
    partitions,
    training,
)
from family_ppo import portable_model_digest
from family_scale import geometric_exclusions, layout, save, validation_partition
from family_study import load_policy
from limit_audit import excursion
from motor_ppo import (
    LayerwiseAdam,
    MusclePolicy,
    Rollout,
    advantages,
    fit_origin,
    initial_shift,
    optimize,
    replay,
    surrogate,
    trainable,
)
from muscle_batch import (
    NativeWorld,
    control_intact,
    credit,
    limit_scales,
    recovered_ticks,
    substep_clearance,
)
from physics import mj, project
from squat_reach import Posture, objective
from subjects import Shape, build


class Conditions(unittest.TestCase):
    def test_validation_reuses_bodies_without_losing_conditions(self):
        for cases in (training(labels(original()), 256), partitions()["blind"]):
            for n in (1, 7, 12):
                chunks = [validation_partition(cases, i, n) for i in range(n)]
                merged = [case for chunk in chunks for case in chunk]
                self.assertEqual(labels(merged), labels(cases))
                lengths = [len(labels(chunk)) for chunk in chunks]
                self.assertLessEqual(max(lengths) - min(lengths), 1)
                self.assertLessEqual(len(merged), len(cases) + n - 1)

    def test_geometry_selection_is_frozen_before_ppo(self):
        initial = labels(original())
        order = labels(training(initial, 64))
        excluded = order[20:23]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "geometry.csv"
            path.write_text(
                "case,ik_path\n"
                + "".join(f"{k},{int(k not in excluded)}\n" for k in order)
            )
            self.assertEqual(geometric_exclusions(path, 64), excluded)
            with self.assertRaises(ValueError):
                geometric_exclusions(path, 256)
        cases = training(initial, 64, excluded=excluded)
        self.assertEqual(labels(cases), [k for k in order if k not in excluded])
        _, rows = layout(cases, 61)
        self.assertEqual(sorted(rows[0]), list(range(61)))
        for invalid in (initial[:1], excluded * 2, ["phantom"]):
            with self.assertRaises(ValueError):
                training(initial, 64, excluded=invalid)

    def test_portable_reset_preserves_all_other_bytes(self):
        if mj.__version__ != "3.16.0":
            self.skipTest("Portable MJB path detection is version specific")

        def check(folder, force=10):
            paths = (
                b"mesh.stl\0"
                + folder
                + b"/musclemimic_models/model/scene/musclemimic_skybox.png\0"
            )
            data = (
                b"header"
                + np.int64(len(paths)).tobytes()
                + bytes(2100)
                + paths
                + bytes([force])
            )
            return portable_model_digest(
                np.frombuffer(data, dtype=np.uint8), paths
            ).hexdigest()

        self.assertEqual(check(b"/old"), check(b"/different-path"))
        self.assertNotEqual(check(b"/old"), check(b"/old", 11))

    def test_split(self):
        groups = partitions()
        known = labels(original())
        train = training(known, 1024)
        self.assertEqual(len(train), 129)
        self.assertEqual(len(labels(train)), 1024)
        widths = {w for _, ww in train for w in ww}
        subjects = {s for s, _ in train}
        for name in ("blind", "blind_broad", "blind_extreme"):
            for s, ww in evaluation(name, labels(train)):
                self.assertTrue(s == Shape() or s not in subjects)
                self.assertTrue(all(w not in widths for w in ww[-3:]))
        self.assertEqual(len(labels(groups["blind"])), 80)
        for band, name in enumerate(("additional", "broad", "extreme")):
            for s, _ in groups[name]:
                u = abs(np.asarray(s.values()) - 1)
                self.assertTrue((u <= np.asarray(BANDS[band]) + 1e-10).all())
                if band:
                    self.assertTrue((u > np.asarray(BANDS[band - 1]) + 1e-10).any())
        with self.assertRaises(ValueError):
            evaluation("blind", labels(groups["blind"]))
        with self.assertRaises(ValueError):
            training(known[:-1], 64)
        more = [*known, labels(train)[20]]
        self.assertEqual(training(more, 64), training(known, 64))
        with self.assertRaises(ValueError):
            training(more, 16)
        with self.assertRaises(ValueError):
            training([*known, labels(groups["blind"])[0]], 1024)

    def test_schedule_preserves_actual_body(self):
        for count, pairs in ((64, 16), (256, 1024), (1024, 4096)):
            plan = training(labels(original()), count)
            ids, rows = layout(plan, pairs)
            subject = np.repeat(np.arange(len(plan)), [len(ww) for _, ww in plan])
            for row in rows:
                np.testing.assert_array_equal(subject[row], ids)
                self.assertEqual(len(row), pairs)
            self.assertEqual(set(np.concatenate(rows)), set(range(count)))
            if count <= pairs:
                self.assertEqual(np.bincount(rows[0]).min(), pairs // count)
        with self.assertRaises(ValueError):
            layout(original(), 1)
        with self.assertRaises(ValueError):
            layout(original(), 17)


class JointEvents(unittest.TestCase):
    def test_duration_peak_and_complete_recovery(self):
        q = np.zeros((8, 2))
        q[1, 0] = -np.deg2rad(0.003)
        q[2, 0] = -np.deg2rad(0.27)
        q[3, 1] = np.deg2rad(1.1)
        a = excursion(q, np.zeros(2), np.full(2, np.deg2rad(1)))
        self.assertEqual(a[:3], (1, 0, "min"))
        self.assertAlmostEqual(a[3], 0.003)
        self.assertEqual(a[4], 3)
        self.assertAlmostEqual(a[5], 0.27)

    def test_micro_recovery_never_awards_a_success(self):
        # Simulated detector inputs only. The raw physics arrays are untouched.
        measures = torch.zeros(80, 6, 12, dtype=torch.float64)
        measures[:, :, 8:11] = 1
        measures[10, :, 2] = 402
        measures[10, :, 4:6] = 40
        measures[10, :, 6:8] = -1
        per_step = torch.ones(400, 6, dtype=torch.float64)
        per_step[49:51, 1] = -0.003
        per_step[49:60, 2] = -0.003
        per_step[49:51, 3] = -0.003
        per_step[50, 3] = -0.25
        per_step[-1, 4] = -0.003
        per_step[49:51, 5] = -0.003
        measures[10, 5, 10] = 0
        q = per_step.reshape(80, 5, 6).transpose(1, 2)
        measures[:, :, 8] = q.amin(2)
        before = measures.clone()
        mask = recovered_ticks(q, control_intact(measures), 0.057, 10)
        self.assertEqual(mask.nonzero().tolist(), [[9, 1], [10, 1]])
        hard = credit(measures, 400)
        soft = credit(measures, 400, recovered=mask)
        self.assertEqual(hard["hit"].int().tolist(), [1, 0, 0, 0, 0, 0])
        self.assertEqual(hard["valid"].tolist(), [80, 9, 9, 9, 79, 9])
        self.assertEqual(soft["valid"].tolist(), [80, 80, 9, 9, 79, 9])
        self.assertTrue(torch.equal(hard["hit"], soft["hit"]))
        self.assertTrue(torch.equal(measures, before))
        self.assertLess(soft["score"][1], soft["score"][0])

    def test_mixed_model_per_substep_matches_serial(self):
        models = [build(), build(Shape(1.024, 1, 1))]
        env = NativeWorld(models[0], 2, 2, subjects=(models, [0, 1]), trace_limits=True)
        scale = limit_scales(models[0])
        self.assertEqual(scale[1], 10)
        self.assertAlmostEqual(scale[0], np.rad2deg(0.001))
        try:
            initials, refs = [], []
            for m in models:
                d = mj.MjData(m)
                project(m, d)
                d.qpos[2] += 0.2
                d.act[:] = 0.1
                mj.mj_forward(m, d)
                refs.append(d)
                initials.append(np.r_[d.qpos, d.qvel, d.act])
            env.start(torch.tensor(np.stack(initials)))
            u = torch.full((2, 354), 0.11, dtype=torch.float64)
            actual, obs = env.step(u)
            self.assertTrue(torch.allclose(substep_clearance(env).amin(1), obs[:, 8]))
            for i, (m, d) in enumerate(zip(models, refs, strict=True)):
                d.ctrl[:] = u[i]
                for k in range(5):
                    mj.mj_step(m, d)
                    np.testing.assert_allclose(
                        env.joint_trace[i, k],
                        d.qpos[m.jnt_qposadr[env.idx]],
                        atol=1e-12,
                        rtol=0,
                    )
                np.testing.assert_allclose(
                    actual[i], np.r_[d.qpos, d.qvel, d.act], atol=1e-12, rtol=0
                )
        finally:
            env.close()

    def test_analytic_kinematic_jacobian(self):
        m = build(Shape(1.02, 1.01, 0.96))
        p = Posture(m, m.qpos0)
        rng = np.random.default_rng(11)
        y = p.start + rng.normal(size=len(p.start)) * 0.06
        vec = rng.normal(size=len(y))
        eps = 1e-6
        for loose in (False, True):

            def value(v, task=loose):
                return objective(p, v, p.start, 1, task_only=task)

            predicted = objective(p, y, p.start, 1, True, task_only=loose) @ vec
            actual = (value(y + eps * vec) - value(y - eps * vec)) / (2 * eps)
            np.testing.assert_allclose(predicted, actual, rtol=2e-6, atol=1e-5)


class MusclePPO(unittest.TestCase):
    def test_layerwise_relative_update_and_resume(self):
        from copy import deepcopy

        dense = torch.nn.Parameter(torch.tensor([0.005, 0.004]))
        bias = torch.nn.Parameter(torch.tensor([1.3, -2.5]))
        params = [dense, bias]
        optim = LayerwiseAdam(params, lr=1e-6)
        originals = [p.detach().clone() for p in params]
        dense.grad = torch.tensor([1.0, -2.0])
        bias.grad = torch.tensor([1e-12, -1e-12])
        optim.step()
        for before, after in zip(originals, params, strict=True):
            delta = before - after.detach()
            self.assertAlmostEqual(
                float(delta.norm() / before.norm()), 1e-6, delta=6e-8
            )
            self.assertGreater(float(delta @ after.grad), 0)
        resumed = [torch.nn.Parameter(p.detach().clone()) for p in params]
        other = LayerwiseAdam(resumed, lr=1e-5)
        other.load_state_dict(deepcopy(optim.state_dict()))
        for a, b in zip(params, resumed, strict=True):
            a.grad = b.grad = torch.tensor([-0.01, 0.05])
        optim.step()
        other.step()
        for a, b in zip(params, resumed, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_recenter_shifts_only_observation(self):
        torch.manual_seed(7)
        net = synthetic()
        h = len(net.body.bias)
        dims = net.body.axes.shape[1] + net.body.response.shape[1]
        net.response_context = torch.nn.Parameter(torch.randn(8, 2) * 0.001)
        net.response_map = torch.nn.Parameter(torch.randn(h * 2, dims) * 0.001)
        x = torch.randn(8, 358, dtype=torch.float64)
        c = torch.randn(8, 4)
        first = x.clone()
        origin = fit_origin(net, x, c)
        agent = MusclePolicy(net, sensor_origin=origin)
        code, residual = agent.context(c, x)
        z = (x[:, net.body.indices] - residual - origin) / net.body.scale
        torch.testing.assert_close(
            z.float(), initial_shift(net, code), atol=1e-6, rtol=1e-5
        )
        agent(x, (code, residual))
        self.assertTrue(torch.equal(x, first))

    def test_added_conditions_preserve_old_predictions(self):
        torch.manual_seed(61)
        net = synthetic().double()
        protected = torch.randn(4, 4, dtype=torch.float64)
        st = torch.randn(4, 358, dtype=torch.float64)
        before = net(st, net.encode(protected), feedback=False)[0]
        hidden = torch.eye(5, dtype=torch.float64)
        examples = [(np.full(4, 0.2), np.zeros((5, 358)), np.full((5, 354), 0.1))]
        error = extend_conditions(net, protected, hidden, examples)
        self.assertLess(error, 1e-8)
        after = net(st, net.encode(protected), feedback=False)[0]
        torch.testing.assert_close(before, after, rtol=1e-10, atol=1e-10)

    def test_ratio_is_joint_before_clipping(self):
        torch.manual_seed(49)
        old = torch.randn(2, 4, 354, dtype=torch.float64)
        now = old + 0.00001 * torch.randn_like(old)
        eps = torch.randn_like(old)
        sigma = 0.001
        adv = advantages(torch.tensor([1.0, -1.0, 0.0, 1.0]))
        obj, kl, _ = surrogate(now, old, eps, sigma, adv)
        val = old + eps * sigma
        a, b = [torch.distributions.Normal(x, sigma) for x in (now, old)]
        r = (a.log_prob(val) - b.log_prob(val)).sum(-1).exp()
        torch.testing.assert_close(
            -obj, torch.minimum(adv * r, adv * r.clamp(0.8, 1.2))
        )
        torch.testing.assert_close(kl, torch.distributions.kl_divergence(a, b).sum(-1))
        with self.assertRaises(ValueError):
            surrogate(now, old, eps, 0, adv)

    def test_recurrent_replay_and_load(self):
        torch.manual_seed(22)
        net = synthetic()
        h = len(net.body.bias)
        dims = net.body.axes.shape[1] + net.body.response.shape[1]
        net.response_context = torch.nn.Parameter(torch.randn(8, 2) * 0.001)
        net.response_map = torch.nn.Parameter(torch.randn(h * 2, dims) * 0.001)
        p = MusclePolicy(net, True)
        states = torch.randn(7, 4, 358)
        c = torch.randn(4, 4)
        original_state = states.clone()
        with torch.no_grad():
            ctx = p.context(c, states[0])
            memory = None
            means = []
            for x in states:
                u, memory = p(x, ctx, memory)
                means.append(u)
            old = torch.stack(means)
        self.assertTrue(torch.equal(states, original_state))
        active = torch.ones((7, 4), dtype=torch.bool)
        active[3:, 0] = False
        batch = Rollout(
            states,
            c,
            old,
            torch.randn_like(old),
            active,
            {"score": torch.tensor([1.0, 2.0, -2.0, 1.0])},
            0.001,
        )
        self.assertEqual(float(replay(p, batch, grad=False, horizon=3)[1]), 0.0)
        optimizer = torch.optim.Adam(trainable(p).values(), lr=1e-7)
        out = optimize(p, optimizer, batch, epochs=1, max_kl=0.025, horizon=3)
        self.assertLessEqual(out["kl"], 0.025)
        self.assertGreater(out["epochs_accepted"], 0)
        self.assertGreater(out["change"]["motor.nominal"], 0)
        self.assertGreater(out["command_rms"], 0)
        self.assertNotIn("motor.body.base", trainable(p))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            save(p.record({"mujoco": mj.__version__}), path)
            loaded, _ = load_policy(path)
            step1, step2 = [net.controller(c[0]) for net in (p, loaded)]
            for x in states:
                torch.testing.assert_close(step1(x[0]), step2(x[0]), rtol=0, atol=0)
