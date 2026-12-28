"""The compact pipeline must accept only physical diagnostic controls."""

from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from motionlab.experiments import cli, study
from motionlab.experiments.runtime import backend_options, KERNELS, WARP_OPTIONS
from native_eval_pipeline import main as benchmark, parser


class Controls(unittest.TestCase):
    def test_benchmark_defaults_keep_profiling_off(self):
        p = parser()
        args = ["output", "--native", "audit"]
        normal = p.parse_args(args)
        traced = p.parse_args([*args, "--profile-stride", "11"])
        self.assertEqual(normal.profile_stride, 0)
        self.assertEqual(traced.profile_stride, 11)
        for key, value in vars(normal).items():
            if key != "profile_stride":
                self.assertEqual(value, getattr(traced, key))

    def test_train_and_benchmark_use_identical_physics(self):
        with patch.object(cli, "run") as run:
            cmd = ["train", "student.pt", "web", "out", "--device", "cuda:0"]
            cli.main(cmd)
            regular = backend_options(run.call_args.args[0])
            self.assertEqual(regular, dict.fromkeys(WARP_OPTIONS, False))
            cli.main(cmd + ["--fast-physics"])
            fast = backend_options(run.call_args.args[0])
        self.assertEqual(
            fast,
            dict(
                dict.fromkeys(WARP_OPTIONS, True),
                acceleration=dict.fromkeys(KERNELS, True),
            ),
        )
        with patch("native_eval_pipeline.main") as call:
            cli.main(["benchmark", "out", "--fast-physics"])
            parsed = call.call_args.args[0]
        self.assertTrue(parsed.native.is_file())
        self.assertTrue(parsed.fast_physics)
        with self.assertRaisesRegex(ValueError, "serial stages"):
            benchmark(
                parser().parse_args(["out", "--profile-stride", "17", "--fast-physics"])
            )
        for kwargs in [
            dict(device="native"),
            dict(device="cpu"),
            dict(device="cuda:0", slots=3),
            dict(device="cuda:0", recover_limits=True),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                backend_options(SimpleNamespace(fast_physics=True, **kwargs))

    def test_phase_shares_exact_schedule_across_arms(self):
        cases = [("subject", [330])]
        shared = (SimpleNamespace(device="cuda:0"), None, None, None)

        def run(args, *, setup, objective):
            options = backend_options(args)
            self.assertEqual(options, worlds.call_args.kwargs)
            self.assertTrue(all(options["acceleration"].values()))
            keys = (cases, args.web, args.cache, args.device, args.threads, args.pairs)
            opts = dict(options, trace_limits=False, tile_pairs=None, slots=None)
            with setup(*keys, **opts) as value:
                self.assertIs(value, shared)
            with self.assertRaisesRegex(ValueError, "layout"):
                setup(*keys, **dict(opts, acceleration={}))

        with (
            TemporaryDirectory() as td,
            patch.object(
                study, "load_policy", return_value=(None, dict(conditions=[]))
            ),
            patch.object(study, "geometric_exclusions", return_value=[]),
            patch.object(study, "training", return_value=cases),
            patch.object(study, "labels", return_value=["330"]),
            patch.object(study, "worlds", return_value=nullcontext(shared)) as worlds,
            patch.object(study, "Objective"),
            patch.object(study, "run", side_effect=run) as train,
            redirect_stdout(StringIO()),
        ):
            cli.main(
                [
                    "phase",
                    "a.pt",
                    str(Path(td) / "series"),
                    "a.csv",
                    "--arms",
                    "full",
                    "free",
                    "--fast-physics",
                ]
            )
            self.assertEqual(train.call_count, 2)
            worlds.assert_called_once()

    def test_batched_verification_is_opt_in(self):
        cmd = ["panel", "web", "development", "out.csv", "--model", "full", "policy.pt"]
        with patch.object(cli, "evaluate_panel") as regular, patch(
            "native_eval.fast_panel"
        ) as fast:
            cli.main(cmd)
            regular.assert_called_once()
            fast.assert_not_called()
            cli.main(
                cmd + ["--fast-native", "--workers", "22", "--history", "order.csv"]
            )
            fast.assert_called_once_with(
                Path("web"),
                [("full", Path("policy.pt"))],
                "development",
                Path("out.csv"),
                22,
                cache=None,
                history=Path("order.csv"),
                batch_size=7,
            )
