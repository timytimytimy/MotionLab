"""Numerical replay and timing, e.g. python tests/test_native_batch.py --benchmark runs/mix/7/web.npz."""

import csv
import sys
import time
import unittest
from pathlib import Path

import numpy as np

from data import FEET
from environment import Batch
from native_batch import NativeBatch
from physics import mj, model


def fixture():
    # Independent blocks exercise both feet and the non-foot contact channel
    # without private body assets. A different command drives each lane.
    bodies = "".join(
        f'<body name="{name}" pos="{i} 0 0.099"><joint type="slide" axis="0 0 1" '
        f'name="j{i}"/><geom type="sphere" size="0.1" mass="{i + 1}"/></body>'
        for i, name in enumerate((*FEET, "other"))
    )
    return mj.MjModel.from_xml_string(
        '<mujoco><worldbody><geom name="floor" type="plane" size="10 10 0.1"/>'
        + bodies
        + '</worldbody><actuator><motor joint="j0"/></actuator></mujoco>'
    )


def states(ds):
    return np.hstack(
        [
            np.stack([getattr(d, k) for d in ds])
            for k in ("qpos", "qvel", "act", "qacc_warmstart", "sensordata")
        ]
    )


class NativeTests(unittest.TestCase):
    def test_limits_and_warnings(self):
        m = fixture()
        ds = [mj.MjData(m) for _ in range(2)]
        with self.assertRaises(ValueError):
            NativeBatch(m, [ds[0], ds[0]], 2)
        with self.assertRaises(ValueError):
            NativeBatch(fixture(), ds, 1)
        b = NativeBatch(m, ds, 2)
        self.addCleanup(b.close)
        with self.assertRaises(ValueError):
            b.integrate(np.full((2, 1), np.nan))
        with self.assertRaises(ValueError):
            b.integrate(np.zeros((2, 2)))
        ds[1].warning[mj.mjtWarning.mjWARN_BADQPOS].number = 1
        with self.assertRaisesRegex(RuntimeError, "slot=1.*mjWARN_BADQPOS"):
            b.integrate(np.zeros((2, 1)))

    def test_substeps_and_in_place_state(self):
        m = fixture()
        n = 7
        oracle = object.__new__(Batch)
        oracle.m = m
        oracle.ds = [mj.MjData(m) for _ in range(n)]
        oracle.force = np.zeros(6)
        oracle.foot_map = {m.body(name).id: i // 2 for i, name in enumerate(FEET)}
        oracle.sense = type("Floor", (), {"floor": m.geom("floor").id})
        oracle.physical_steps = 0
        oracle.native = None
        runners = [
            NativeBatch(m, [mj.MjData(m) for _ in range(n)], workers)
            for workers in (1, 3, 8)
        ]
        for b in runners:
            self.addCleanup(b.close)
        rng = np.random.default_rng(84)
        for i in range(12):
            if i == 7:
                for ds in (oracle.ds, *(b.ds for b in runners)):
                    mj.mj_resetData(m, ds[2])
            u = rng.normal(size=(n, 2)).astype(np.float32)[:, ::2]
            loads = oracle.integrate(u)
            self.assertEqual(loads.shape, (n, 5, 3))
            if i == 0:
                self.assertTrue((loads > 0).all())
            for b in runners:
                np.testing.assert_array_equal(loads, b.integrate(u))
                np.testing.assert_array_equal(states(oracle.ds), states(b.ds))
                np.testing.assert_array_equal(
                    [d.time for d in b.ds], [d.time for d in oracle.ds]
                )

    def test_stock_body(self):
        web = Path("runs/mix/7/web.npz")
        if not web.exists():
            self.skipTest("Private Web initial states unavailable")
        raw = dict(np.load(web))
        m = model()
        a, b = [Batch(m, raw, 42, n=5, threads=t, ground=True) for t in (0, 3)]
        self.addCleanup(b.native.close)
        rng = np.random.default_rng(11)
        for _ in range(20):
            u = np.clip(a.current["act"] + rng.normal(0, 0.003, (5, m.nu)), 0, 1)
            result = a.step(u)
            other = b.step(u)
            np.testing.assert_array_equal(states(a.ds), states(b.ds))
            np.testing.assert_array_equal(a.obs().numpy(), b.obs().numpy())
            for left, right in zip(result[1:], other[1:], strict=True):
                np.testing.assert_array_equal(left, right)
            for k, v in result[0].items():
                np.testing.assert_array_equal(v, other[0][k])
        self.assertEqual(a.physical_steps, b.physical_steps)


def benchmark(path):
    """Two sweeps of equal inputs. Time only the entire integration call."""
    m = model()
    raw = dict(np.load(path))
    order = (0, 1, 2, 4, 5, 7, 10, 20)
    reference = []
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(
        [
            "repeat",
            "threads",
            "control_steps",
            "seconds",
            "steps_per_s",
            "max_load_error",
            "max_state_error",
        ]
    )
    for rep, sweep in enumerate((order, order[::-1]), 1):
        for threads in sweep:
            env = Batch(m, raw, 19, threads=threads)
            rng = np.random.default_rng(42)
            elapsed = load_error = state_error = 0.0
            for i in range(64):
                u = np.clip(env.current["act"] + rng.normal(0, 0.003, (20, m.nu)), 0, 1)
                t = time.perf_counter()
                loads = env.integrate(u)
                elapsed += time.perf_counter() - t
                data = states(env.ds)
                if len(reference) <= i:
                    reference.append((loads, data))
                else:
                    load_error = max(load_error, np.abs(reference[i][0] - loads).max())
                    state_error = max(state_error, np.abs(reference[i][1] - data).max())
                    np.testing.assert_array_equal(loads, reference[i][0])
                    np.testing.assert_array_equal(data, reference[i][1])
                if i % 16 == 15:
                    for j in range(20):
                        env.reset(j)
                env.current = env.sense.read(env.ds)
            if env.native is not None:
                env.native.close()
            output.writerow(
                [rep, threads, 1280, elapsed, 1280 / elapsed, load_error, state_error]
            )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--benchmark"]:
        benchmark(Path(sys.argv[2]))
    else:
        unittest.main()
