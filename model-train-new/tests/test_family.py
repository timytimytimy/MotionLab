"""One-movement training, failure masks, conditional inputs and actual motor authority."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import independent, mj, retarget
from motionlab.body.resets import load_starts
from motionlab.body.subjects import Shape, build, neutral, standing
from motionlab.data.examples import attach, subject
from motionlab.data.feedback import ResponsiveMotor, paired_excitations
from motionlab.data.search import return_error
from motionlab.infra.native import NativeWorld
from motionlab.models.latent import FamilyActor
from motionlab.models.policies import load_policy
from motionlab.tasks.squat import credit
from motionlab.training.conditioning import (
    FamilyMotor,
    admitted,
    context_basis,
    hinge_features,
    measurements,
)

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
