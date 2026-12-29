"""Wire a screened teaching library to one fresh 354-channel tracking expert."""

import argparse
import json
import tempfile
from collections import defaultdict
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from motionlab.body.high_flexion import source, tracking_body
from motionlab.body.physics import mj
from motionlab.body.subjects import Shape
from motionlab.body.token_layout import BodyLayout
from motionlab.data.tracking import partition, prepare
from motionlab.evaluation.atg_preview import TRACK
from motionlab.evaluation.phase_starts import candidates, qualify
from motionlab.evaluation.tracking import assess
from motionlab.experiments.settings import defaults
from motionlab.experiments.workspace import MIB, workdir
from motionlab.infra.landmarks import Landmarks
from motionlab.infra.native import backend
from motionlab.infra.storage import digest
from motionlab.models.body_transformer import BodyActorCritic, BodyTransformer
from motionlab.models.dense_expert import DenseActor, DenseExpert
from motionlab.tasks.tracking import PHASES, TARGET_SHAPE, Clock, Targets
from motionlab.training import dense_ppo, window_ppo
from motionlab.training.actor_critic import TrackingPPO
from motionlab.training.lattice import Lattice
from motionlab.training.output_lattice import OutputLattice
from motionlab.training.phase_mix import PhaseMix
from motionlab.training.tracking_rollout import rollout

VERSION = "tracking/v1"
BOUND = 128 * MIB


def dense(args):
    return getattr(args, "expert", None) == "kinesis"


def restore_policy(record):
    if record["architecture"] == DenseExpert.architecture:
        return DenseExpert.restore(record)
    return BodyActorCritic.restore(record)


def arguments(p):
    p.add_argument("library", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--donor", type=Path, default=Path("runs/experiments/65/donor/knee.npz")
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check",
        action="store_true",
        help="One transient optimizer check, no saved weights",
    )
    mode.add_argument(
        "--updates",
        type=int,
        help="Explicit total PPO batches, including any resumed batches",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--decisions-per-batch",
        type=int,
        help="Collect this many real decisions before each PPO update",
    )
    p.add_argument("--policy-device", choices=("cpu", "mps"))
    p.add_argument(
        "--expert",
        choices=("transformer", "kinesis"),
        help="Optional KINESIS-style direct MLP, independent critic and matrix Lattice",
    )
    p.add_argument(
        "--metal-attention",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use tiled FP32 attention on the temporary MPS replica",
    )
    p.add_argument("--microbatch", type=int, help="Memory tile, not an optimizer batch")
    p.add_argument("--reset-activation", choices=("recruit", "zero"))
    p.add_argument("--training-stop", choices=("strict", "markers", "prefix"))
    p.add_argument(
        "--training-score", choices=("match", "kinesis", "progress", "continuous")
    )
    p.add_argument("--expert-gamma", type=float, help="Dense expert discount per 40 ms")
    p.add_argument(
        "--onset-severity",
        action="store_true",
        default=None,
        help="Measure joint/contact severity at first breach, without scoring later samples",
    )
    p.add_argument(
        "--expert-rms",
        type=float,
        help="Initial joint noise RMS per muscle, before clipping",
    )
    p.add_argument(
        "--expert-shared",
        type=float,
        help="Initial shared fraction of total excitation variance",
    )
    p.add_argument(
        "--expert-kl", type=float, help="Bound actor KL on the entire on-policy batch"
    )
    p.add_argument(
        "--fixed-exploration-basis",
        action="store_true",
        default=None,
        help="Use the initial output projection for Lattice noise, with learned scales",
    )
    p.add_argument(
        "--mirror-weight", type=float, help="Training-only sagittal equivariance loss"
    )
    p.add_argument(
        "--early-feedback",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Credit every valid 10 ms interval before failure",
    )
    p.add_argument(
        "--control-ms",
        type=int,
        choices=(40, 20, 10),
        help="Control period. Faster decisions require --early-feedback",
    )
    p.add_argument(
        "--lattice-share",
        type=float,
        help="Initial shared variance fraction in (0,1), fixed unless --lattice-learn",
    )
    p.add_argument(
        "--lattice-learn",
        choices=BodyActorCritic.lattice_modes,
        help="Learn log scales for both branches or one ablation (initial share 0.5)",
    )
    p.add_argument(
        "--lattice-period", type=int, help="Decisions per shared latent draw"
    )
    p.add_argument(
        "--lattice-center",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Subtract the muscle-wise common feature before normalization",
    )
    for k, v in defaults["track"].items():
        p.add_argument("--" + k.replace("_", "-"), type=type(v))
    p.add_argument(
        "--slots",
        type=int,
        nargs="+",
        help="Optional training slots, never held-out clips",
    )
    for flag in ("standing", "adaptive", "goal", "match"):
        p.add_argument("--" + flag, action=argparse.BooleanOptionalAction, default=None)


def tracking_clock(args):
    return Clock(
        getattr(args, "control_ms", 40), getattr(args, "early_feedback", False)
    )


def settings(opts):
    values = dict(
        defaults["track"],
        standing=False,
        adaptive=True,
        goal=True,
        match=True,
        slots=None,
    )
    if opts.check and opts.resume or not opts.check and opts.updates < 1:
        raise ValueError("Specify --check or a positive total update count")
    if opts.resume:
        old = json.loads((opts.out / "config.json").read_text())
        if old["options"].get("activation_input"):
            raise ValueError(
                "Cannot resume a retired activation shortcut with the original actor"
            )
        # Keep legacy metadata for the exact config comparison on resume.
        values.update(old["options"])
    if (
        getattr(opts, "control_ms", None) is not None
        or getattr(opts, "early_feedback", None) is not None
    ):
        values.setdefault("control_ms", 40)
        values.setdefault("early_feedback", False)
    if getattr(opts, "expert", None) is not None:
        values["expert"] = opts.expert
    kinesis = values.get("expert") == "kinesis"
    if kinesis:
        if any(
            getattr(opts, k, None) is not None
            for k in (
                "lattice_learn",
                "lattice_share",
                "lattice_period",
                "lattice_center",
                "sigma",
                "max_kl",
            )
        ) or getattr(opts, "metal_attention", False):
            raise ValueError(
                "Dense expert requires its own covariance and --expert-kl for optional guarding"
            )
        if not opts.resume:
            values.update(
                epochs=10,
                lr=5e-5,
                value_lr=3e-4,
                clip_epsilon=0.2,
                gamma=0.99,
                gae_lambda=0.95,
                policy_grad_clip=25.0,
                chunk_size=4096,
                lattice_learn="both",
                lattice_period=1,
                initial_log_std=0.0,
            )
        values.pop("sigma", None)
        values.pop("max_kl", None)
        if not (
            getattr(opts, "decisions_per_batch", None)
            or values.get("decisions_per_batch")
        ):
            raise ValueError("Dense expert requires fixed-decision PPO")
    if getattr(opts, "fixed_exploration_basis", None):
        if not kinesis:
            raise ValueError("A fixed noise basis requires the dense expert")
        values["fixed_exploration_basis"] = True
    if getattr(opts, "onset_severity", None):
        values["onset_severity"] = True
    for key in (
        "expert_gamma",
        "expert_rms",
        "expert_shared",
        "expert_kl",
        "mirror_weight",
    ):
        value = getattr(opts, key, None)
        if value is None:
            continue
        if not kinesis or not np.isfinite(value) or value <= 0:
            raise ValueError(f"Expected positive dense expert option: {key}")
        if key in ("expert_gamma", "expert_shared") and value >= 1:
            raise ValueError(f"Expected {key} in (0, 1)")
        values["gamma" if key == "expert_gamma" else key] = value
    if getattr(opts, "lattice_learn", None) is not None:
        values["lattice_learn"] = opts.lattice_learn
    if getattr(opts, "metal_attention", None) is not None:
        values["metal_attention"] = opts.metal_attention
    if "lattice_learn" in values and not kinesis:
        values.setdefault("lattice_share", 0.5)
    fields = ("lattice_share", "lattice_period", "lattice_center")
    if not kinesis and any(
        getattr(opts, k, None) is not None or k in values for k in fields
    ):
        for k, default in zip(fields, (0.0, 1, False), strict=True):
            values.setdefault(k, default)
    population = dict(
        policy_device="cpu",
        microbatch=8,
        reset_activation="recruit",
        training_stop="strict",
        training_score="match",
        decisions_per_batch=0,
    )
    if any(getattr(opts, k, None) is not None or k in values for k in population):
        for key, val in population.items():
            values.setdefault(key, val)
    for key, value in vars(opts).items():
        if key in values and value is not None:
            values[key] = value
    if opts.check:
        values["horizon"] = min(8, values["horizon"])
    args = argparse.Namespace(**values)
    if (
        getattr(args, "training_stop", None) == "prefix"
        or getattr(args, "training_score", None) in ("progress", "continuous")
    ) and not kinesis:
        raise ValueError("The prefix study requires the dense tracking expert")
    if (
        getattr(args, "training_score", None) == "continuous"
        and args.training_stop != "prefix"
    ):
        raise ValueError("Continuous credit requires first-breach termination")
    if getattr(args, "onset_severity", False) and not (
        kinesis
        and args.training_stop == "prefix"
        and args.training_score in ("progress", "continuous")
    ):
        raise ValueError("Onset severity requires dense prefix scoring")
    if values.get("metal_attention") and values.get("policy_device") != "mps":
        raise ValueError("--metal-attention requires --policy-device mps")
    tracking_clock(args)
    if "lattice_share" in values:
        Lattice(args.lattice_share, args.lattice_period, args.lattice_center)
    if (
        min(args.lanes, args.threads, args.candidates, args.epochs, args.horizon) < 1
        or args.seed < 0
        or args.lr <= 0
        or (not kinesis and (args.max_kl <= 0 or not 0 < args.sigma < 1))
        or (kinesis and args.decisions_per_batch < 2)
    ):
        raise ValueError("Invalid PPO setup")
    if "decisions_per_batch" in values and (
        min(args.decisions_per_batch, args.microbatch) < 1
        or opts.check
        or args.device != "native"
        or tracking_clock(args) != Clock()
        or not args.match
        or not args.goal
        or not getattr(args, "lattice_learn", None)
        or args.lattice_period != 1
    ):
        raise ValueError(
            "Fixed-decision PPO requires --updates, native 40 ms, goals, match, learned period-one Lattice and a positive --decisions-per-batch"
        )
    return args


class Library:
    def __init__(self, root, donor, args):
        self.clock = tracking_clock(args)
        self.rows = partition(root, TRACK, "train", slots=args.slots)
        data = source(donor)
        by_shape = {}
        self.models = []
        self.clips = []
        for row in self.rows:
            key = tuple(row["case"]["shape"])
            if key not in by_shape:
                by_shape[key] = tracking_body(data, Shape(*key))
            m = by_shape[key]
            self.models.append(m)
            self.clips.append(
                prepare(
                    m,
                    root,
                    row,
                    feedback=self.clock.early_feedback
                    or hasattr(args, "decisions_per_batch"),
                )
            )
        self.unique = list(by_shape.values())
        self.layout = BodyLayout.from_model(self.unique[0])
        if not all(
            self.layout.matches(BodyLayout.from_model(m)) for m in self.unique[1:]
        ):
            raise ValueError("Token layouts differ")
        if args.lanes < len(self.unique):
            raise ValueError("Need at least one lane per selected body")
        self.ids = [i % len(self.unique) for i in range(args.lanes)]
        self.weight = np.array(
            [
                -self.unique[i].opt.gravity[2] * self.unique[i].body_subtreemass[1]
                for i in self.ids
            ]
        )
        self.pool = defaultdict(list)
        self.starts, self.log = [], []
        pending = candidates(self.clips, self.models, args.seed, args.candidates)
        while chunk := list(islice(pending, 40)):
            passed, journal = qualify(self.clips, self.models, chunk, args.threads)
            self.starts.extend(passed)
            self.log.extend(journal)
        for s in self.starts:
            self.pool[id(self.models[s.clip]), s.phase].append(s)
        for m in self.unique:
            if not any(self.pool[id(m), j] for j in range(len(PHASES))):
                raise ValueError("No physically qualified start for selected body")

    def sample(self, mix, rng, standing):
        phases = (
            np.zeros(len(self.ids), dtype=int)
            if standing
            else mix.draw(rng, len(self.ids))
        )
        selected = []
        for i, phase in zip(self.ids, phases, strict=True):
            model = id(self.unique[i])
            choices = self.pool[model, phase]
            if not choices:
                if standing:
                    raise ValueError("Standing reset unavailable")
                available = np.array(
                    [bool(self.pool[model, j]) for j in range(len(PHASES))]
                )
                p = mix.probabilities() * available
                phase = rng.choice(len(p), p=p / p.sum())
                choices = self.pool[model, phase]
            selected.append(choices[rng.integers(len(choices))])
        return selected

    def fresh(self, args):
        # Estimate input scales from training subjects only. The actor owns
        # its original output layer and initialization.
        x = np.stack([clip.condition for clip in self.clips])
        scale = np.maximum(x.std(0), [0.05, 0.02, 0.02, 0.01, 5, 5])
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(args.seed)
            if dense(args):
                return DenseExpert(
                    DenseActor(
                        self.layout,
                        target_shape=TARGET_SHAPE,
                        max_frames=args.lanes,
                        body_center=x.mean(0),
                        body_scale=scale,
                    )
                )
            actor = BodyTransformer(
                self.layout,
                rich=False,
                body_center=x.mean(0),
                body_scale=scale,
                target_shape=TARGET_SHAPE,
                history_stride=tracking_clock(args).stride,
                max_frames=args.lanes
                if hasattr(args, "decisions_per_batch")
                else (8 if args.device == "native" else 32),
            )
            return BodyActorCritic(
                actor,
                sigma=args.sigma,
                lattice_learn=getattr(args, "lattice_learn", None),
            )


class Session:
    def __init__(self, library, args, device, saved=None):
        self.args = args
        self.rng = np.random.default_rng(args.seed)
        self.white = torch.Generator(device=device).manual_seed(args.seed + 1)
        self.lattice = self.latent_rng = None
        self.discount = {}
        self.update_windows = window_ppo.update
        if dense(args):
            self.lattice = OutputLattice()
            self.discount = dict(gamma=args.gamma, lam=args.gae_lambda)
            self.update_windows = dense_ppo.update
        elif hasattr(args, "lattice_share"):
            self.lattice = Lattice(
                args.lattice_share, args.lattice_period, args.lattice_center
            )
        if self.lattice is not None:
            self.latent_rng = torch.Generator(device=device).manual_seed(args.seed + 2)
        self.mix = PhaseMix(adaptive=args.adaptive)
        self.step = 0
        self.history = []
        if saved is None:
            self.policy = library.fresh(args)
            if dense(args):
                if getattr(args, "fixed_exploration_basis", False):
                    self.policy.actor.fix_exploration_basis()
                self.lattice.initialize(
                    self.policy.actor,
                    rms=getattr(args, "expert_rms", None),
                    fraction=getattr(args, "expert_shared", None),
                )
        else:
            self.policy = restore_policy(saved["policy"])
            if dense(args) != isinstance(self.policy, DenseExpert):
                raise ValueError("Wrong tracking expert for this checkpoint")
            if dense(args) and (
                (self.policy.actor.exploration_basis is not None)
                != getattr(args, "fixed_exploration_basis", False)
            ):
                raise ValueError("Checkpoint noise projection mismatch")
            if self.policy.lattice_learn != getattr(args, "lattice_learn", None):
                raise ValueError("Checkpoint Lattice scale configuration mismatch")
            if self.policy.actor.history_stride != tracking_clock(args).stride:
                raise ValueError("Checkpoint control interval mismatch")
            if not library.layout.matches(self.policy.actor.layout):
                raise ValueError("Layout changed since checkpoint")
            self.step = saved["step"]
            self.history = saved["history"]
            self.rng.bit_generator.state = saved["rng"]
            self.white.set_state(saved["white"])
            if ("latent_rng" in saved) != (self.lattice is not None):
                raise ValueError("Checkpoint exploration law mismatch")
            if self.lattice is not None:
                self.latent_rng.set_state(saved["latent_rng"])
            self.mix = PhaseMix.restore(saved["mix"])
        self.policy.to(device)
        self.ppo = (
            dense_ppo.DensePPO(self.policy, args)
            if dense(args)
            else TrackingPPO(self.policy, args.lr, args.max_kl)
        )
        if saved is not None:
            self.ppo.opt.load_state_dict(saved["optimizer"])

    def record(self, config):
        return dict(
            config=config,
            step=self.step,
            history=self.history,
            policy=self.policy.record(),
            optimizer=self.ppo.opt.state_dict(),
            rng=self.rng.bit_generator.state,
            white=self.white.get_state(),
            **(
                {"latent_rng": self.latent_rng.get_state()}
                if self.lattice is not None
                else {}
            ),
            mix=self.mix.state(),
        )

    def advance(self, library, reader, weight):
        args = self.args
        t0 = perf_counter()
        starts = library.sample(self.mix, self.rng, args.standing)
        phases = [s.phase for s in starts]
        plan = Targets(
            reader.world,
            library.clips,
            starts,
            args.horizon * library.clock.stride,
            clock=library.clock,
        )
        sample = rollout(
            self.policy,
            reader,
            plan,
            weight,
            rng=self.white,
            lattice=self.lattice,
            latent_rng=self.latent_rng,
            show_goal=args.goal,
            use_match=args.match,
        )
        b = sample.batch
        spent = int(b.duration.sum().item() * 20)
        t1 = perf_counter()
        stats = self.ppo.update(b, args.epochs)
        t2 = perf_counter()
        if not args.standing:
            self.mix.observe(phases, sample.errors().cpu().numpy())
        self.step += 1
        result = dict(
            step=self.step,
            phases=np.bincount(phases, minlength=5).tolist(),
            next_probabilities=self.mix.probabilities().tolist(),
            credited_substeps=spent,
            physical_substeps=(
                b.duration.numel() * 5 * library.clock.ticks
                if reader.world.engine == "warp"
                else spent
            ),
            rollout_s=t1 - t0,
            update_s=t2 - t1,
            **stats,
        )
        self.history.append(result)
        detail = [
            dict(
                lane=i,
                slot=library.rows[s.clip]["case"]["slot"],
                phase=PHASES[s.phase],
                index=s.step,
                ticks=int(t),
                failed=bool(f),
                reward=float(v),
            )
            for i, (s, t, f, v) in enumerate(
                zip(
                    starts,
                    4 * b.duration.sum(0).cpu().numpy(),
                    strict_terminal_mask(sample).cpu().numpy(),
                    b.reward.sum(0).cpu().numpy(),
                    strict=True,
                )
            )
        ]
        return result, detail


def strict_terminal_mask(sample):
    from motionlab.tasks.squat import strict_terminal

    live = sample.batch.duration > 0
    return (
        strict_terminal(sample.metrics).unflatten(0, (len(live), -1)).any(1) & live
    ).any(0)


def verify_snapshot(saved, config, live, lib, device):
    if saved["config"] != config or saved["step"] != live.step:
        raise ValueError("Unmatched tracking configuration")
    loaded = Session(lib, live.args, device, saved)
    if live.lattice is not None:
        torch.testing.assert_close(
            live.latent_rng.get_state(), loaded.latent_rng.get_state(), atol=0, rtol=0
        )
    for before, after in (
        (live.policy.state_dict(), loaded.policy.state_dict()),
        (live.ppo.opt.state_dict(), loaded.ppo.opt.state_dict()),
        (live.white.get_state(), loaded.white.get_state()),
    ):
        torch.testing.assert_close(before, after, atol=0, rtol=0)
    if (
        loaded.mix.state() != live.mix.state()
        or loaded.rng.bit_generator.state != live.rng.bit_generator.state
        or loaded.history != live.history
    ):
        raise ValueError("Nonreproducible phase sampler or journal")


def optimize(run, lib, args, config, total, resume):
    t0 = perf_counter()
    if args.device == "native":
        scope = nullcontext()
    else:
        from motionlab.infra.warp import warp_scope

        scope = warp_scope(args.device)
    with scope:
        world = backend(
            lib.unique[0],
            args.lanes,
            args.threads,
            args.device,
            subjects=(lib.unique, lib.ids),
        )
        try:
            reader = Landmarks(world, TRACK, ("sacrum", "lumbar1"))
            weights = torch.as_tensor(
                lib.weight, device=world.device, dtype=world.dtype
            )
            saved = (
                torch.load(run.latest(), map_location="cpu", weights_only=True)
                if resume
                else None
            )
            if saved is not None and (
                saved["config"] != config or saved["step"] >= total
            ):
                raise ValueError("Resume requires identical setup and a larger total")
            live = Session(lib, args, world.device, saved)
            params = sum(p.numel() for p in live.policy.parameters())
            setup = perf_counter() - t0
            print(
                f"params={params} device={args.device} lanes={args.lanes} setup={setup:.2f}s",
                flush=True,
            )
            latest = []
            while live.step < total:
                result, latest = live.advance(lib, reader, weights)
                print(json.dumps(result), flush=True)
                run.snapshot(
                    live.step,
                    live.record(config),
                    bound=BOUND,
                    validate=lambda obj: verify_snapshot(
                        obj, config, live, lib, world.device
                    ),
                )
            return params, setup, live.history, latest
        finally:
            world.close()


def execute(opts):
    args = settings(opts)
    torch.set_num_threads(args.threads)
    start = perf_counter()
    config = dict(
        version=VERSION,
        check=opts.check,
        options=vars(args),
        mujoco=mj.__version__,
        torch=str(torch.__version__),
        numpy=np.__version__,
        library=digest(opts.library / "catalogue.json"),
        recipe=digest(opts.library / "recipe.json"),
        donor=digest(opts.donor),
        markers=list(TRACK),
        phase_order=list(PHASES),
        dt_s=0.002,
        decision_s=tracking_clock(args).control_ms / 1000,
    )
    total = 1 if opts.check else opts.updates
    if opts.resume and json.loads((opts.out / "config.json").read_text()) != config:
        raise ValueError("Do not change tracking options or data on resume")
    if hasattr(args, "decisions_per_batch"):
        from motionlab.experiments.decision_tracking import train

        return train(opts, args, config, start)
    with workdir(opts.out, resume=opts.resume, peak=BOUND) as run:
        if not opts.resume:
            run.json("config.json", config)
        lib = Library(opts.library, opts.donor, args)
        if not opts.resume:
            run.csv("qualification.csv", lib.log)
        ready = perf_counter()
        if opts.check:
            # CPU-only and deterministic. Build it from the same seed to avoid
            # advancing either the phase sampler or the on-policy noise stream.
            initial_actor = lib.fresh(args).actor.eval()
            run.csv(
                "before-native.csv",
                [
                    assess(initial_actor, m, r, show_goal=args.goal)
                    for m, r in zip(lib.models, lib.clips, strict=True)
                ],
            )
            del initial_actor
        prior = perf_counter()
        print(
            f"qualified={len(lib.starts)}/{len(lib.log)} bodies={len(lib.unique)} prepare={ready - start:.2f}s",
            flush=True,
        )
        # Check-mode snapshots exercise the same verifier, then release all weights.
        with tempfile.TemporaryDirectory(
            dir=run.root
        ) if opts.check else nullcontext() as tmp:
            with workdir(
                Path(tmp) / "transient", peak=BOUND
            ) if opts.check else nullcontext(run) as saved:
                params, setup, history, detail = optimize(
                    saved, lib, args, config, total, opts.resume
                )
                path = saved.latest()
                sha = digest(path)
                snapshot = torch.load(path, map_location="cpu", weights_only=True)
                actor = BodyTransformer.restore(snapshot["policy"]["actor"]).eval()
        stamp = perf_counter()
        if opts.check and not history[-1]["accepted"]:
            raise RuntimeError("Integration check did not accept any PPO step")
        tag = f"{total:06}"
        run.csv(f"attempts-{tag}.csv", detail)
        run.json("curve.json", history, replace=True)
        evaluation = [
            assess(actor, m, r, show_goal=args.goal)
            for m, r in zip(lib.models, lib.clips, strict=True)
        ]
        run.csv(f"native-{tag}.csv", evaluation)
        report = dict(
            mode="transient" if opts.check else "ppo",
            updates=total,
            params=params,
            checkpoint_sha256=sha,
            retained=not opts.check,
            verified=True,
            qualified=len(lib.starts),
            proposed=len(lib.log),
            setup_s=setup,
            preparation_s=ready - start,
            before_eval_s=prior - ready,
            optimization_and_restore_s=stamp - prior,
            native_attempts=len(evaluation),
            native_atg=sum(r["historic_atg"] for r in evaluation),
            native_s=perf_counter() - stamp,
            wall_s=perf_counter() - start,
        )
        run.json("summary.json", report, replace=True)
        print(json.dumps(report), flush=True)
    return 0
