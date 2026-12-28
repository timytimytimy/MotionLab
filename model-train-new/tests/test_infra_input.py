"""The compact pipeline must accept only physical diagnostic controls."""

import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from motionlab.experiments import cli, study
from motionlab.experiments.pipeline import main as benchmark
from motionlab.experiments.pipeline import native_defaults, parser
from motionlab.experiments.runtime import KERNELS, WARP_OPTIONS, backend_options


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
        with patch("motionlab.experiments.pipeline.main") as call:
            cli.main(["benchmark", "out", "--fast-physics"])
            parsed = call.call_args.args[0]
        self.assertTrue(parsed.native.is_file())
        self.assertTrue(parsed.fast_physics)
        with self.assertRaisesRegex(ValueError, "serial stages"):
            benchmark(
                parser().parse_args(["out", "--profile-stride", "17", "--fast-physics"])
            )
        for kwargs in [
            {"device": "native"},
            {"device": "cpu"},
            {"device": "cuda:0", "slots": 3},
            {"device": "cuda:0", "recover_limits": True},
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
            patch.object(study, "load_policy", return_value=(None, {"conditions": []})),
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

    def test_gpu_auto_respects_platform_schedule_and_overrides(self):
        cmd = [
            "train",
            "student.pt",
            "web",
            "out",
            "--pairs",
            "256",
            "--device",
            "cuda:0",
        ]
        with (
            patch.object(cli, "run") as run,
            patch(
                "motionlab.experiments.runtime.verified_cuda", return_value=True
            ) as verified,
        ):
            cli.main(cmd)
            opts = run.call_args.args[0]
            auto = backend_options(opts)
            self.assertEqual(auto["acceleration"], dict.fromkeys(KERNELS, True))
            self.assertNotIn("acceleration", backend_options(opts, task=object()))
            for flags in (
                ["--no-fast-physics"],
                ["--recover-limits"],
                ["--slots", "64"],
                ["--tile-pairs", "8"],
                ["--pairs", "32"],
                ["--device", "cpu"],
            ):
                cli.main(cmd + flags)
                self.assertNotIn("acceleration", backend_options(run.call_args.args[0]))
            cli.main(cmd + ["--compact", "--dynamics-only", "--parallel-paths"])
            partial = backend_options(run.call_args.args[0])
            self.assertFalse(partial["fused_mass"])
            self.assertNotIn("acceleration", partial)
            verified.return_value = False
            self.assertEqual(backend_options(opts), dict.fromkeys(WARP_OPTIONS, False))

    def test_reject_dispatch_without_kernel_dependencies(self):
        for flags in (
            {"specialize_factor": True},
            {"concurrent": True},
            {"unknown": True},
            {"graph_pack": 1},
            [],
        ):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                backend_options(
                    SimpleNamespace(
                        device="cuda:0",
                        compact=True,
                        dynamics_only=True,
                        acceleration=flags,
                    )
                )

    def test_qualified_benchmark_and_manual_cpu_paths(self):
        with patch("motionlab.experiments.pipeline.verified_native", return_value=True):
            for flags, expected in (
                ([], (22, 7, True, True)),
                (["--no-fast-native"], (18, 1, False, False)),
                (["--batch-size", "8", "--no-native-group"], (18, 8, True, False)),
            ):
                args = parser().parse_args(["out", *flags])
                native_defaults(args)
                self.assertEqual(
                    (
                        args.workers,
                        args.batch_size,
                        args.compile_rows,
                        args.native_group,
                    ),
                    expected,
                )

    def test_auto_panel_only_admits_ppo_and_can_repeat_scalar(self):
        from motionlab.evaluation.native_eval_batches import InferenceMismatch

        with (
            TemporaryDirectory() as td,
            patch.object(cli, "verified_native", return_value=True),
            patch.object(cli, "evaluate_panel") as regular,
            patch("motionlab.evaluation.native_eval.fast_panel") as fast,
        ):
            weights = Path(td) / "model.pt"
            cmd = [
                "panel",
                "web",
                "development",
                str(Path(td) / "out.csv"),
                "--model",
                "sample",
                str(weights),
            ]
            torch.save({"architecture": "conditional-muscle-v1"}, weights)
            cli.main(cmd)
            regular.assert_called_once()
            fast.assert_not_called()
            torch.save({"architecture": "muscle-ppo-v1"}, weights)
            cli.main(cmd)
            self.assertEqual(fast.call_args.args[-1], 22)
            self.assertEqual(fast.call_args.kwargs["batch_size"], 7)
            cli.main(cmd + ["--no-fast-native"])
            self.assertEqual(regular.call_count, 2)
            fast.side_effect = InferenceMismatch("unsupported BLAS")
            cli.main(cmd)
            self.assertEqual(regular.call_count, 3)
            with self.assertRaises(InferenceMismatch):
                cli.main(cmd + ["--fast-native"])
            fast.side_effect = FloatingPointError("nonfinite physics")
            with self.assertRaisesRegex(FloatingPointError, "physics"):
                cli.main(cmd)

    def test_unverified_native_uses_scalar_unless_requested(self):
        cmd = ["panel", "web", "development", "out.csv", "--model", "full", "policy.pt"]
        with (
            patch.object(cli, "evaluate_panel") as regular,
            patch("motionlab.evaluation.native_eval.fast_panel") as fast,
        ):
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
