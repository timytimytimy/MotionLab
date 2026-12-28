"""The neural policy, simulator, trainer and independent certification have separate contracts."""

import ast
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from motionlab.body.physics import mj
from motionlab.data.artifacts import save
from motionlab.data.cohort import labels, original, partitions, training
from motionlab.data.student_data import ledger
from motionlab.evaluation.evidence import clean_results, training_baseline
from motionlab.experiments.checkpoints import extension, publish, read_resume, restore
from motionlab.experiments.cli import main
from motionlab.training.loop import initialize
from motionlab.training.ppo import trainable
from tests.test_family import synthetic
from tests.test_student_data import metadata

ROOT = Path(__file__).resolve().parents[1]


def imports(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (x.name for x in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield node.module or ""
            for item in node.names:
                yield f"{node.module}.{item.name}"


class Dependencies(unittest.TestCase):
    def test_physics_and_evaluation_never_import_the_trainer(self):
        package = ROOT / "motionlab"
        for path in [
            *(package / "infra").glob("*.py"),
            *(package / "models").glob("*.py"),
            *(package / "body").glob("*.py"),
            *(package / "evaluation").glob("native_eval*.py"),
            package / "evaluation" / "metrics.py",
            package / "evaluation" / "panels.py",
            package / "evaluation" / "validation.py",
        ]:
            with self.subTest(file=path.name):
                blocked = (
                    "motionlab.training",
                    "motionlab.experiments",
                    "motionlab.data.teacher",
                    "motionlab.tasks",
                )
                self.assertEqual(
                    [name for name in imports(path) if name.startswith(blocked)], []
                )
        for file in ("ppo.py", "sampling.py", "exploration.py", "loop.py"):
            self.assertFalse(
                any(
                    name.startswith(
                        (
                            "motionlab.infra",
                            "motionlab.tasks",
                            "motionlab.body.physics",
                            "mujoco",
                            "motionlab.experiments",
                        )
                    )
                    for name in imports(package / "training" / file)
                )
            )

    def test_phase_routes_through_the_experiment_runner(self):
        with patch("motionlab.experiments.cli.study") as study:
            main(
                [
                    "phase",
                    "student.pt",
                    "exp",
                    "baseline.csv",
                    "--arms",
                    "free",
                    "--resume",
                    "last.pt",
                ]
            )
        args = study.call_args.args[0]
        self.assertEqual(
            (args.arms, args.resume, args.updates, args.pairs),
            (["free"], Path("last.pt"), 16, 256),
        )


class Evaluation(unittest.TestCase):
    def test_preview_can_recover_extension_candidates_without_admitting_dev(self):
        meta = metadata(ledger())
        known = set(meta["conditions"])
        cases = labels(training(labels(original()), 304))
        extra = next(k for k in cases[256:] if k not in known)
        dev = labels(partitions()["dev"])[0]
        rows = [
            {
                "case": k,
                "policy": "student",
                "feedback": 1,
                "noise_seed": 0,
                "sigma": 0,
                "success": int(k in (extra, dev, cases[0])),
            }
            for k in [*cases, dev]
        ]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            student = root / "student.json"
            student.write_text(json.dumps(meta))
            results = root / "results.csv"
            self.write(results, rows)
            args = [
                "harvest",
                "web",
                str(student),
                str(root / "out"),
                "--preview",
                "--source",
                "student",
                "no-file-expected",
                str(results),
            ]
            with patch("builtins.print"):
                self.assertEqual(main(args), {})
                self.assertEqual(main(args + ["--count", "304"]), {extra: "student"})
                self.write(results, [*rows, rows[0]])
                with self.assertRaises(ValueError):
                    main(args + ["--count", "304"])
            self.assertFalse((root / "out").exists())

    @staticmethod
    def write(path, rows):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_mismatched_or_incomplete_results_never_count_as_evidence(self):
        cases = labels(training(labels(original()), 256))
        rows = [
            {
                "policy": "student",
                "case": k,
                "feedback": 1,
                "shared_feedback": 0,
                "rep": 1,
                "noise_seed": 0,
                "sigma": 0,
                "goal_mm": 400,
                "period_ticks": 461,
                "uninterrupted_ticks": 461,
                "success": int(i < 2),
            }
            for i, k in enumerate(cases)
        ]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "results.csv"
            self.write(p, rows)
            baseline = training_baseline(p)
            for delta in (
                {"case": "unrelated"},
                {"case": cases[1]},
                {"noise_seed": 7},
                {"uninterrupted_ticks": 460},
                {"shared_feedback": 1},
                {"sigma": 0.1},
            ):
                with self.subTest(delta=delta):
                    self.write(p, [{**rows[0], **delta}, *rows[1:]])
                    with self.assertRaises(ValueError):
                        training_baseline(p)
            self.write(p, rows[:-1])
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                training_baseline(p)
            self.write(
                p,
                [
                    dict(row, policy="candidate", success=int(i in [1, 2]))
                    for i, row in enumerate(rows)
                ],
            )
            candidate = clean_results(p, cases, ["candidate"])["candidate"]
            self.assertEqual(
                candidate.compare(baseline),
                {
                    "cases": 256,
                    "baseline": 2,
                    "success": 2,
                    "retained": 1,
                    "lost": 1,
                    "gained": 1,
                },
            )


def recurrent():
    net = synthetic()
    width = net.body.axes.shape[1] + net.body.response.shape[1]
    net.response_context = torch.nn.Parameter(torch.randn(8, 2) * 0.001)
    net.response_map = torch.nn.Parameter(
        torch.randn(2 * len(net.body.bias), width) * 0.001
    )
    return net


class Resume(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.args = SimpleNamespace(
            out=self.out,
            relative=False,
            context_only=False,
            layerwise=True,
            lr=1e-6,
            seed=7,
            optimizer=True,
            save_every=4,
            keep=[1],
            updates=2,
        )
        self.teacher = initialize(recurrent(), None, "cpu", self.args)
        self.meta = {
            "conditions": labels(original()),
            "mujoco": mj.__version__,
            "period": 461,
            "block": 4,
            "goal": 400,
        }
        self.config = dict(
            self.meta,
            student="parent",
            cases=labels(original()),
            cohort="set",
            torch=str(torch.__version__),
            device="native",
            pairs=3,
            count=16,
            recenter=False,
            compact=True,
            dynamics_only=False,
            recover_limits=False,
            sigma=0.0006,
            max_kl=0.025,
            epochs=2,
            threads=1,
            error=0.0,
            trainable={k: v.numel() for k, v in trainable(self.teacher.actor).items()},
            **{k: v for k, v in vars(self.args).items() if k != "out"},
        )
        self.path = self.out / "policy.pt"

    def test_evaluator_failure_preserves_optimizer_both_streams_and_inference_snapshot(
        self,
    ):
        learner = self.teacher
        for p in trainable(learner.actor).values():
            p.grad = torch.ones_like(p)
        learner.optimizer.step()
        for g in (learner.rng, learner.error_rng):
            torch.randn(23, generator=g)

        def fail(update, path):
            self.assertEqual((update, path.name), (1, "step1.pt"))
            self.assertTrue(path.is_file() and self.path.is_file())
            raise RuntimeError("stopped evaluator")

        with self.assertRaisesRegex(RuntimeError, "stopped evaluator"):
            publish(learner, self.args, self.meta, self.config, 1, fail)
        with self.assertRaisesRegex(ValueError, "complete"):
            read_resume(self.out / "step1.pt")
        args = extension("student", "web", self.path, self.out / "next", None, 1)
        dest = initialize(recurrent(), None, "cpu", args)
        for key, value in (
            ("lr", 0.01),
            ("objective", {"arm": "changed"}),
            ("parallel_paths", True),
            ("acceleration", {"graph_pack": True}),
        ):
            with self.assertRaises(ValueError):
                restore(dest, args, dict(self.config, **{key: value}))
        self.assertEqual(restore(dest, args, self.config.copy()), 1)
        for left, right in zip(
            learner.actor.parameters(), dest.actor.parameters(), strict=True
        ):
            self.assertTrue(torch.equal(left, right))
        for g, h in [(learner.rng, dest.rng), (learner.error_rng, dest.error_rng)]:
            self.assertTrue(
                torch.equal(torch.randn(12, generator=g), torch.randn(12, generator=h))
            )
        self.assertTrue(dest.optimizer.state)
        for left, right in zip(
            learner.optimizer.state.values(), dest.optimizer.state.values(), strict=True
        ):
            for key, value in left.items():
                torch.testing.assert_close(value, right[key], atol=0, rtol=0)

    def test_extension_keeps_the_exact_physical_dispatch(self):
        from motionlab.experiments.runtime import backend_options

        fast = backend_options(SimpleNamespace(device="cuda:0", fast_physics=True))
        config = dict(self.config, device="cuda:0", **fast)
        publish(self.teacher, self.args, self.meta, config, 1)
        args = extension("student", "web", self.path, self.out / "next", None, 1)
        self.assertEqual(backend_options(args), fast)
        with self.assertRaisesRegex(ValueError, "physical dispatch"):
            restore(self.teacher, args, dict(config, acceleration=None))

    def test_automatic_backend_never_upgrades_an_existing_checkpoint(self):
        from motionlab.experiments.runtime import backend_options

        args = SimpleNamespace(
            device="cuda:0", fast_physics=None, pairs=256, resume=self.path
        )
        saved = dict(self.config, device="cuda:0", pairs=256)
        publish(self.teacher, self.args, self.meta, saved, 1)
        with patch("motionlab.experiments.runtime.verified_cuda", return_value=True):
            self.assertNotIn("acceleration", backend_options(args))
            args.fast_physics = True
            with self.assertRaisesRegex(ValueError, "dispatch"):
                backend_options(args)
        fast = backend_options(SimpleNamespace(device="cuda:0", fast_physics=True))
        publish(self.teacher, self.args, self.meta, dict(saved, **fast), 1)
        args.fast_physics = None
        self.assertEqual(backend_options(args), fast)
        args.fast_physics = False
        with self.assertRaisesRegex(ValueError, "dispatch"):
            backend_options(args)

    def test_pre_selection_adam_requires_the_original_layout(self):
        # Earlier 354-channel snapshots stored the full ordered Adam group
        # without a parameter selection manifest. Never infer it from count alone.
        names = (
            "encoder",
            "readout",
            "expected",
            "nominal",
            "response_context",
            "response_map",
            "body.encoder",
            "body.bias",
            "body.axes",
            "body.response",
            "body.projection",
            "body.phase",
            "body.forecast",
        )
        publish(self.teacher, self.args, self.meta, self.config, 1)
        record = read_resume(self.path)
        record.pop("sensor_origin", None)
        settings = record["settings"]
        settings["task"] = "train"
        for k in ("context_only", "trainable", "recenter", "layerwise", "objective"):
            settings.pop(k, None)
        record["state"] = {key: torch.zeros(i + 1) for i, key in enumerate(names)}
        record["optimizer"] = {
            "param_groups": [dict(params=list(range(len(names))), weight_decay=0.0)],
            "state": {
                i: dict(
                    step=torch.tensor(64.0), exp_avg=t.clone(), exp_avg_sq=t.clone()
                )
                for i, t in enumerate(record["state"].values())
            },
        }
        original = self.out / "early.pt"
        torch.save(record, original)
        derived = read_resume(original, metadata_only=True)["settings"]
        self.assertFalse(derived["context_only"])
        self.assertEqual(
            derived["trainable"], {"motor." + k: i + 1 for i, k in enumerate(names)}
        )
        self.assertNotIn(
            "context_only", torch.load(original, weights_only=True)["settings"]
        )
        record["optimizer"]["state"][1]["exp_avg_sq"] = torch.zeros(1)
        torch.save(record, original)
        with self.assertRaisesRegex(ValueError, "Adam state"):
            read_resume(original)

    def test_changed_update_and_missing_stream_are_rejected(self):
        publish(self.teacher, self.args, self.meta, self.config, 1)
        data = read_resume(self.path)
        save(dict(data, update=2), self.path)
        with self.assertRaisesRegex(ValueError, "metadata"):
            read_resume(self.path)
        del data["error_rng"]
        save(data, self.path)
        with self.assertRaisesRegex(ValueError, "complete"):
            read_resume(self.path)
