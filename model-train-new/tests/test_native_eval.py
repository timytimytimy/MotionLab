"""Native audit contract. No training or cloud resources are required."""

import csv
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from motionlab.body.subjects import build
from motionlab.data.cohort import digest, labels, partitions
from motionlab.evaluation import native_eval, result
from motionlab.evaluation.native_eval_check import compare
from motionlab.evaluation.validation import evaluate
from motionlab.infra.native_eval_engine import Body, Lane, LaneGroup


class PhysicsContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = build()
        cls.body = Body.from_model(cls.m)
        cls.initial = np.r_[cls.m.qpos0, np.zeros(cls.m.nv + cls.m.na)]

    def test_every_sensor_and_original_guard(self):
        # Independent fixture, not a control policy or training sample.
        m = self.m
        period = 111
        rng = np.random.default_rng(402)
        commands = rng.uniform(0.0, 0.12, ((period + 3) // 4, m.nu))
        reference = evaluate(
            dict(initial=self.initial, period=period),
            lambda d, x, t: commands[t // 4],
            1,
            m,
        )
        for full in [True, False]:
            lane = Lane(self.body, self.initial, period, full_forward=full)
            while not lane.done:
                lane.advance(commands[lane.tick // 4], 4)
            trial = lane.trial()
            self.assertEqual(trial.keys(), reference.keys())
            for k in reference:
                np.testing.assert_allclose(
                    trial[k],
                    reference[k],
                    rtol=0,
                    atol=1e-10 if k == "loads" else 1e-12,
                    err_msg=k,
                )
            for k in (
                "success",
                "first_failure",
                "attempt_ticks",
                "uninterrupted_ticks",
            ):
                self.assertEqual(result(m, trial, 400)[k], result(m, reference, 400)[k])
            with self.assertRaises(ValueError):
                lane.advance(commands[0], 4)

    def test_short_block_nonfinite_and_stop(self):
        lane = Lane(self.body, self.initial, 1)
        with self.assertRaises(RuntimeError):
            lane.trial()
        with self.assertRaises(FloatingPointError):
            lane.advance(np.full(self.m.nu, np.nan), 4)
        with self.assertRaises(ValueError):
            lane.advance(np.zeros(10), 4)
        lane.advance(np.zeros(self.m.nu), 4)
        self.assertEqual(lane.trial()["loads"].shape, (1, 5, 3))
        # A safety stop within a decision block must not integrate the suffix.
        low = self.initial.copy()
        low[2] = 0.4
        low[3:7] = [2**-0.5, 2**-0.5, 0.0, 0.0]
        lane = Lane(self.body, low, 8)
        lane.advance(np.zeros(self.m.nu), 4)
        self.assertTrue(lane.done)
        self.assertEqual(lane.tick, 1)
        self.assertAlmostEqual(lane.d.time, 0.01)

    def test_reject_wrong_step(self):
        old = self.m.opt.timestep
        try:
            self.m.opt.timestep = 0.004
            with self.assertRaises(ValueError):
                Body.from_model(self.m)
        finally:
            self.m.opt.timestep = old

    def test_group_matches_scalar_at_every_decision(self):
        initial = self.initial.copy()
        low = initial.copy()
        low[2] = 0.4
        low[3:7] = [2**-0.5, 2**-0.5, 0.0, 0.0]

        def fresh():
            return [Lane(self.body, x, 17) for x in (initial, low, initial)]

        scalar, packed = fresh(), fresh()
        group = LaneGroup(packed, 4)
        rng = np.random.default_rng(41)
        for _ in range(5):
            cmd = rng.uniform(0, 0.1, (3, self.m.nu))
            for lane, row in zip(scalar, cmd, strict=True):
                if not lane.done:
                    lane.advance(row, 4)
            alive = group.advance(cmd)
            self.assertEqual(alive, sum(not lane.done for lane in scalar))
            np.testing.assert_array_equal(
                group.observations, np.stack([lane.state for lane in scalar])
            )
            if not alive:
                break
        self.assertEqual(packed[1].tick, 1)
        self.assertEqual(packed[0].tick, 17)
        for a, b in zip(scalar, packed, strict=True):
            for k, v in a.trial().items():
                np.testing.assert_array_equal(v, b.trial()[k])
        with self.assertRaises(ValueError):
            group.advance(cmd)


def meta():
    return dict(cohort=digest(), period=461, goal=400, block=4, conditions=[])


class ServiceContract(unittest.TestCase):
    def test_manifest(self):
        m = meta()
        self.assertEqual(native_eval.check_metadata(m), ((), ()))
        for changed in (
            dict(block=3),
            dict(rl_conditions=labels(partitions()["dev"])),
            dict(goal=405),
            dict(cohort="stale"),
        ):
            with self.assertRaises(ValueError):
                native_eval.check_metadata(m | changed)

    def test_publish_compare_and_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            example = dict(
                case="a",
                policy="4",
                seconds=2.0,
                first_failure="",
                success=1,
                attempt_ticks=461,
                uninterrupted_ticks=461,
            )
            before = root / "before.csv"
            after = root / "after.csv"
            native_eval.publish(before, [example, example | {"policy": "8"}])
            native_eval.publish(after, [example | {"seconds": 1.0}])
            self.assertTrue(compare(before, [after], ["4"])["exact"])
            with self.assertRaises(ValueError):
                compare(before, [after])
            with self.assertRaises(ValueError):
                compare(before, [after, after], ["4"])
            with self.assertRaises(FileExistsError):
                native_eval.publish(after, [example])
            different = root / "different.csv"
            native_eval.publish(different, [example | {"uninterrupted_ticks": 460}])
            self.assertFalse(compare(before, [different], ["4"])["exact"])
            with after.open() as f:
                self.assertEqual(list(csv.DictReader(f))[0]["seconds"], "1.0")

    def test_stream_groups(self):
        # Only checkpoint I/O and solver work are stubbed here.
        cases = [("unused", [1, 2])]
        sample = [
            native_eval.Case(k, i, None, None, None) for i, k in enumerate(("a", "b"))
        ]

        def run_case(case, model, info, full):
            return [(case, None, 0.0)], 0.1, 0.2

        def report(case, *unused):
            return dict(
                case=case.label, attempt_ticks=5, success=int(case.label == "b")
            )

        model = torch.nn.Identity()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(native_eval, "labels", return_value=["a", "b"]),
            patch.object(native_eval, "prepare", return_value=sample),
            patch.object(native_eval, "load_policy", return_value=(model, meta())),
            patch.object(native_eval, "one", side_effect=run_case),
            patch.object(native_eval, "evaluate_trial", side_effect=report),
            native_eval.Evaluator(Path(tmp), cases, 2) as e,
        ):
            messages = [
                dict(name=f"m{k}", checkpoint="f", output=str(Path(tmp) / f"{k}.csv"))
                for k in (4, 8, 16)
            ]
            requests = io.StringIO("".join(json.dumps(m) + "\n" for m in messages))
            output = io.StringIO()
            with patch("sys.stdin", requests), redirect_stdout(output):
                self.assertEqual(native_eval.serve(e, 0.5), 0)
            events = [json.loads(s) for s in output.getvalue().splitlines()]
            self.assertEqual(
                [r["event"] for r in events], ["ready", "done", "done", "done"]
            )
            self.assertEqual([r["hits"] for r in events[1:]], [1, 1, 1])
            self.assertTrue(all(Path(msg["output"]).is_file() for msg in messages))
            with self.assertRaises(ValueError):
                e.run("m4", "f")
            rows, _ = e.run("m4", "f", reset=True)
            self.assertEqual([r["delta"] for r in rows], [0, 0])


@unittest.skipUnless(
    os.environ.get("MOTIONLAB_AUDIT_POLICY"),
    "Optional real checkpoint regression, see docs/NATIVE_EVAL.md",
)
class TrainedController(unittest.TestCase):
    def test_closed_loop_replay(self):
        from copy import deepcopy

        from motionlab.body.subjects import Shape
        from motionlab.evaluation import simulate
        from motionlab.evaluation.native_eval_batches import CompiledRows, tile
        from motionlab.models.policies import load_policy

        checkpoint = Path(os.environ["MOTIONLAB_AUDIT_POLICY"])
        web = Path(os.environ.get("MOTIONLAB_AUDIT_WEB", "runs/web-source"))
        net, info = load_policy(checkpoint)
        net.eval().requires_grad_(False)
        native_eval.check_metadata(info)
        frozen = deepcopy(net.state_dict())
        cases = native_eval.prepare((Shape(), [330, 430]), web, None)
        original = [
            simulate(
                c.body.model,
                c.initial,
                net.controller(c.condition),
                info["block"],
                info["period"],
            )
            for c in cases
        ]
        traced = CompiledRows(net, cases)
        packed_net = CompiledRows(net, cases, pack=True)
        for model, packed in [
            (net, False),
            (traced, False),
            (traced, True),
            (packed_net, True),
        ]:
            computed, _, _ = tile(cases, model, info, False, native_group=packed)
            for ref, (case, actual, _) in zip(original, computed, strict=True):
                for key in ref:
                    np.testing.assert_array_equal(ref[key], actual[key], err_msg=key)
                self.assertEqual(
                    result(case.body.model, ref, info["goal"]),
                    result(case.body.model, actual, info["goal"]),
                )
        for name, value in net.state_dict().items():
            self.assertTrue(torch.equal(value, frozen[name]), name)


if __name__ == "__main__":
    unittest.main()
