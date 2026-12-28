"""Terminal prefixes, paired RNG, strict limits and actual CPU lane retirement."""

import unittest

import numpy as np
import torch

from motionlab.body.physics import mj
from motionlab.data.cohort import labels, original, training
from motionlab.infra.compact import CompactWorld, PhysicsPool
from motionlab.infra.layout import layout, tiled_layout
from motionlab.infra.native_batch import NativeBatch
from motionlab.tasks import squat
from motionlab.training.ppo import advantages
from motionlab.training.sampling import collect
from tests.test_native_batch import fixture


class Scripted:
    dtype = torch.float32
    device = torch.device("cpu")
    engine = "native"
    joint_trace = None
    lanes = 6

    def start(self, initial):
        self.x = initial.clone()
        self.calls = torch.zeros(self.lanes, dtype=torch.int64)
        self.stop = torch.tensor([1, 4, 5, 13, 57, 93])
        return self.x

    def step(self, command, active=None):
        active = (
            torch.ones(self.lanes, dtype=torch.bool)
            if active is None
            else torch.from_numpy(active)
        )
        self.calls[active] += 1
        self.x[active] += command[active]
        out = torch.zeros((self.lanes, 12))
        out[:, 8:11] = 1
        out[:, 2] = 402 * (self.calls == 3)
        out[:, 4:6] = out[:, 2:3] * 0.1
        out[:, 6:8] = -1
        # Test first failure only, including a one-off 0.003 degree excursion.
        out[self.calls == self.stop, 8] = -0.003
        out[1, 10] = float(self.calls[1] != 4)
        return self.x, out


class Actor:
    def context(self, c, x):
        return c

    def __call__(self, x, context, memory):
        # Scripted reuses its state buffer, so recurrent memory must own it.
        y = x.clone() if memory is None else x + memory * 0.3
        return torch.sigmoid(y * 0.001 + context), y


class QueueActor(Actor):
    def context(self, c, x):
        return c, None

    def __call__(self, x, context, memory=None):
        return super().__call__(x, context[0], memory)


class TestQueue(PhysicsPool):
    """Exercise the real job/age/retirement logic without a GPU dependency."""

    __test__ = False

    def __init__(self):
        self.root = self
        self.lanes = 2
        self.starts_at = {}

    def start_jobs(self, initial):
        self.initial = self.state = initial.clone()
        self.available = torch.arange(len(initial))
        self.ticks = torch.zeros_like(self.available)
        self.order = self.available[: self.lanes].clone()
        self.current = self
        self.count = self.next_job = self.lanes
        self.refills = self.terminal_inclusive_ticks = self.physical_ticks = 0
        self.tick = 0

    def step(self, commands):
        ids = self.order
        x = self.state[ids] + commands
        age = self.ticks[ids] + 1
        for j in ids[age == 1].tolist():
            self.starts_at[j] = self.tick
        self.tick += 1
        v = x.new_zeros(len(ids), 12)
        v[:, 8:11] = 1
        v[:, 2] = 402 * (age == 3)
        v[:, 4:6] = v[:, 2:3] * 0.1
        v[:, 6:8] = -1
        v[age == torch.tensor([1, 4, 5, 13, 57, 93])[ids], 8] = -0.003
        return x, v

    def _restore(self, slots, jobs):
        self.order[slots] = jobs

    def _pack(self, keep):
        self.order = self.order[keep]
        self.count = self.lanes = len(keep)


class TestCompact(unittest.TestCase):
    def test_queue_refills_after_terminal_and_replays_original_pairs(self):
        x = torch.arange(12).reshape(3, 4).repeat(2, 1).float()

        def run(world):
            return collect(
                world,
                QueueActor(),
                {"period": 61, "block": 4, "goal": 400},
                x,
                x / 7,
                0.002,
                None,
                noise_tile=[torch.Generator().manual_seed(10 + i) for i in range(3)],
                task=squat,
            )

        baseline = run(Scripted())
        pool = TestQueue()
        actual = run(pool)
        self.assertEqual(pool.refills, 4)
        self.assertEqual(pool.starts_at, {0: 0, 1: 0, 2: 1, 3: 4, 4: 6, 5: 17})
        self.assertEqual(pool.ticks.tolist(), [1, 4, 5, 13, 57, 61])
        self.assertEqual(pool.terminal_inclusive_ticks, int(pool.ticks.sum()))
        self.assertTrue(torch.equal(actual.active, baseline.active))
        for key in ("mean", "noise", "state"):
            self.assertTrue(
                torch.equal(
                    getattr(actual, key)[actual.active],
                    getattr(baseline, key)[actual.active],
                )
            )
        for key in ("valid", "hit", "score", "returned", "depth"):
            self.assertTrue(torch.equal(actual.outcome[key], baseline.outcome[key]))

    def test_tiling_preserves_each_509_condition_and_the_physical_subject(self):
        base = labels(original())
        all_labels = labels(training(base, 512))
        plan = training(base, 512, excluded=all_labels[259:262])
        subjects = np.repeat(np.arange(len(plan)), [len(ww) for _, ww in plan])
        _, sequence = layout(plan, 256)
        for pairs in (256, 1024, 2048):
            ids, groups = tiled_layout(plan, pairs, 256)
            for row in groups:
                np.testing.assert_array_equal(subjects[row], ids)
            seen = np.concatenate(
                [groups[i % len(groups)] for i in range(4096 // pairs)]
            )
            expected = np.concatenate([sequence[i % len(sequence)] for i in range(16)])
            np.testing.assert_array_equal(seen, expected)
            self.assertEqual(len(set(seen)), 509)
        with self.assertRaises(ValueError):
            tiled_layout(plan, 512, 253)

    def test_terminal_decision_and_rng(self):
        env = Scripted()
        packed = CompactWorld(env, terminal=squat.strict_terminal)

        def sample(world, n=61):
            gen = torch.Generator().manual_seed(123)
            b = collect(
                world,
                Actor(),
                {"period": n, "block": 4, "goal": 400},
                torch.zeros((6, 4)),
                torch.zeros((6, 4)),
                0.002,
                gen,
                task=squat,
            )
            return b, gen.get_state()

        expected, rng = sample(env)
        for i in range(2):
            result, rng2 = sample(packed)
            self.assertTrue(torch.equal(rng, rng2))
            self.assertEqual(env.calls.tolist(), [1, 4, 5, 13, 57, 61])
            self.assertEqual(packed.physical_ticks, int(env.calls.sum()))
            self.assertEqual(result.active.sum(0).tolist(), [1, 1, 2, 4, 15, 16])
            self.assertTrue(torch.equal(result.active, expected.active))
            for key in ("state", "mean", "noise"):
                self.assertTrue(
                    torch.equal(
                        getattr(result, key)[expected.active],
                        getattr(expected, key)[expected.active],
                    )
                )
            for key in ("valid", "score", "depth", "returned", "hit", "bilateral"):
                self.assertTrue(torch.equal(result.outcome[key], expected.outcome[key]))
            self.assertTrue(
                torch.equal(
                    advantages(result.outcome["score"]),
                    advantages(expected.outcome["score"]),
                )
            )
            self.assertEqual(int(result.outcome["hit"].sum()), 1)
        batch, _ = sample(packed, 101)
        self.assertEqual(env.calls.tolist(), env.stop.tolist())
        self.assertEqual(int(batch.outcome["hit"].sum()), 0)
        env.joint_trace = torch.empty(1)
        with self.assertRaises(ValueError):
            CompactWorld(env, terminal=squat.strict_terminal)

    def test_native_stops_integration_without_restarting_survivors(self):
        m = fixture()
        for threads in (1, 3):
            ds = [mj.MjData(m) for _ in range(5)]
            pool = NativeBatch(m, ds, threads)
            self.addCleanup(pool.close)
            commands = np.arange(5.0)[:, None]
            pool.integrate(commands)
            before = [d.qpos.copy() for d in ds]
            active = np.array([False, True, False, False, True])
            pool.integrate(commands, active=active)
            for i, d in enumerate(ds):
                self.assertAlmostEqual(d.time, 0.02 if active[i] else 0.01)
                if not active[i]:
                    np.testing.assert_array_equal(before[i], d.qpos)
            with self.assertRaises(ValueError):
                pool.integrate(commands, active=active.astype(np.int32))
