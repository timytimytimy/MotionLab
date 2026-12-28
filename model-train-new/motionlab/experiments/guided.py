"""Reference-free neural deployment after model-based policy search."""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import mj
from motionlab.body.subjects import build, standing
from motionlab.data.artifacts import store, write_csv, sha
from motionlab.data.examples import provenance
from motionlab.experiments.scratch import revision
from motionlab.tasks.squat_progress import BLOCK, PERIOD


def arguments(parser):
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser(
        "plan", help="Train a local policy by physical branches and movement costs"
    )
    p.add_argument("web", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--iterations", type=int, default=2)
    p.add_argument("--windows", type=int, default=3)
    p.add_argument("--proposal", choices=("static", "carry", "web"), required=True)
    p = sub.add_parser(
        "probe",
        help="Measure counterfactual muscle responses from a new successful search",
    )
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--history", type=int, default=5)
    p.add_argument("--radius", type=float, default=0.001)
    p = sub.add_parser(
        "fit", help="Learn an autonomous muscle policy using local value updates"
    )
    p.add_argument("branches", type=Path)
    p.add_argument("--out", type=Path, default=os.environ.get("EXPERIMENT_OUT"))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--scale", type=float, required=True)
    p.add_argument(
        "--mode", choices=("reactive", "predictive", "nominal"), required=True
    )
    p.add_argument("--no-feedback", action="store_true")
    p.add_argument("--visits", type=Path, action="append", default=[])
    p.add_argument("--use", choices=("sensory", "dynamics", "both"), default="both")
    p = sub.add_parser(
        "visits",
        help="Measure responses at actual deviations, never copy a failed action",
    )
    p.add_argument("branches", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lanes", type=int, default=96)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=239)
    p.add_argument("--low", type=float, default=1.0e-5)
    p.add_argument("--high", type=float, default=0.001)
    p.add_argument(
        "--hold-error",
        action="store_true",
        help="Use the same error for the entire policy decision",
    )
    p.add_argument(
        "--policy-precision",
        action="store_true",
        help="Preserve the deployed weight precision when sampling student visits",
    )
    p = sub.add_parser(
        "check", help="Start from standing with only a policy and Web standing geometry"
    )
    p.add_argument("web", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checks", type=int, default=0)
    p.add_argument("--seed", type=int, default=8001)
    p.add_argument("--sigma", type=float, default=0.0001)
    p.add_argument(
        "--continuous",
        action="store_true",
        help="Draw independent execution errors every decision, not just the first one",
    )
    p = sub.add_parser(
        "refine", help="Recurrent actor-critic PPO on a newly trained muscle policy"
    )
    p.add_argument("web", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--out", type=Path, default=os.environ.get("EXPERIMENT_OUT"))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--reference", type=Path)
    p.add_argument("--updates", type=int, default=8)
    p.add_argument("--lanes", type=int, default=12)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--sigma", type=float, default=0.0005)
    p.add_argument("--lr", type=float, default=1.0e-7)
    p.add_argument("--critic-lr", type=float, default=0.0003)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--kl", type=float, default=0.025)


def plan(a):
    from motionlab.training.guided import kinematic_targets, improve

    if min(a.windows, a.iterations, a.threads) < 1:
        raise ValueError("Search horizon, budget and thread count must be positive")
    begin = time.perf_counter()
    m = build()
    initial = standing(m, a.web, 350)
    x = stand_state(m, initial)
    target, digest = kinematic_targets(m, x, a.reference, "350-1-1-1")
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / ".active").touch()
    store(
        a.out / "config.json",
        dict(
            args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
            revision=revision(),
            mujoco=mj.__version__,
            physics=provenance(m),
            reset=hashlib.sha256(x.tobytes()).hexdigest(),
            scoring_reference=digest,
            block=BLOCK,
            period=PERIOD,
            implementation={
                p: sha(Path(p))
                for p in (
                    "motionlab/data/search.py",
                    "motionlab/experiments/guided.py",
                    "motionlab/training/guided.py",
                )
            },
        ),
    )
    np.savez_compressed(a.out / "initial.npz", x=x)
    n = (PERIOD + BLOCK - 1) // BLOCK + a.windows
    if a.proposal in ("static", "carry"):
        proposal = np.tile(x[-m.na :], (n, 1))
    elif a.proposal == "web":
        from motionlab.data.search import initial_guess, reference
        from motionlab.data.reference import make_reference

        raw = make_reference(m, initial["stand"], a.web, smooth=True, width=0.350)
        path = a.out / "web.npz"
        np.savez_compressed(path, **raw)
        proposal = initial_guess(
            m, reference(path, m, PERIOD - 61, 61), x, BLOCK, a.windows, shear=True
        )
    with (a.out / "curve.jsonl").open("x") as f:

        def emit(row):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            if row["tick"] % 20 == 0 or row["tick"] in (4, PERIOD):
                print(
                    row["tick"],
                    "drop/target",
                    round(row["depth_mm"], 2),
                    round(row["target_mm"], 2),
                    "joint margin",
                    round(row["margin_deg"], 4),
                    "elapsed",
                    round(row["elapsed_s"], 1),
                    flush=True,
                )

        tape, grade, steps = improve(
            m,
            x,
            target,
            proposal,
            threads=a.threads,
            iterations=a.iterations,
            windows=a.windows,
            report=emit,
            carry=a.proposal == "carry",
        )
    # Only new physical branches are retained here. Never call this a policy pass.
    np.savez_compressed(a.out / "rollout.npz", **tape)
    write_csv(a.out / "evaluation.csv", [grade])
    store(
        a.out / "summary.json",
        dict(
            local_only=True,
            steps=steps,
            replay_steps=5 * len(tape["u"]),
            trace=sha(a.out / "rollout.npz"),
            metric=grade,
            elapsed_s=time.perf_counter() - begin,
        ),
    )
    (a.out / ".active").rename(a.out / ".keep")
    print("local only", grade, flush=True)


def checked_run(source):
    from motionlab.evaluation.metrics import result

    summary = json.loads((source / "summary.json").read_text())
    cfg = json.loads((source / "config.json").read_text())
    m = build()
    if (
        cfg["mujoco"] != mj.__version__
        or cfg["physics"] != provenance(m)
        or cfg["args"]["stage"] != "plan"
    ):
        raise ValueError("Different physics or invalid provenance")
    with np.load(source / "initial.npz", allow_pickle=False) as f:
        x = f["x"]
    if (
        hashlib.sha256(x.tobytes()).hexdigest() != cfg["reset"]
        or sha(source / "rollout.npz") != summary["trace"]
        or not summary.get("local_only")
        or cfg["block"] != BLOCK
        or cfg["period"] != PERIOD
    ):
        raise ValueError("Search and training material mismatch")
    with np.load(source / "rollout.npz", allow_pickle=False) as log:
        tape = dict(log)
    if not summary["metric"]["success"] or not result(m, tape, 400)["success"]:
        raise ValueError("Do not train on failed action sequences")
    return m, x, tape, summary


def probe(a):
    from motionlab.data.feedback import measure_responses

    m, x, tape, s = checked_run(a.source)
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / ".active").touch()
    data, cfg = measure_responses(
        m, x, tape, BLOCK, a.history, a.radius, a.threads, 400, True, inward=True
    )
    np.savez_compressed(a.out / "branches.npz", **data)
    cfg.update(
        steps_2ms=5 * cfg["steps"],
        source=str(a.source),
        trace=s["trace"],
        samples=sha(a.out / "branches.npz"),
        threads=a.threads,
        revision=revision(),
    )
    store(a.out / "config.json", cfg)
    (a.out / ".active").rename(a.out / ".keep")
    print("branches", cfg, flush=True)


def run(a):
    torch.set_num_threads(1)
    if a.stage == "plan":
        return plan(a)
    if a.stage == "probe":
        return probe(a)
    if a.stage == "fit":
        return fit(a)
    if a.stage == "visits":
        from motionlab.data.corrections import collect_visits

        m, x, _, _, _ = load_branches(a.branches)
        return collect_visits(
            m,
            x,
            a.branches,
            a.weights,
            a.out,
            lanes=a.lanes,
            seed=a.seed,
            threads=a.threads,
            low=a.low,
            high=a.high,
            branch_file=a.branches / "branches.npz",
            hold_error=a.hold_error,
            policy_precision=a.policy_precision,
        )
    if a.stage == "check":
        return check(a)
    if a.stage == "refine":
        return refine(a)
    raise ValueError("Unknown stage")


def load_branches(folder):
    cfg = json.loads((folder / "config.json").read_text())
    m, x, tape, plan_stats = checked_run(Path(cfg["source"]))
    if cfg["trace"] != plan_stats["trace"] or cfg["samples"] != sha(
        folder / "branches.npz"
    ):
        raise ValueError("Unmatched branch dataset")
    with np.load(folder / "branches.npz", allow_pickle=False) as f:
        data = dict(f)
    if not np.array_equal(data["action"], tape["u"][::BLOCK]) or not np.array_equal(
        data["obs"][:, : len(x)], tape["states"][:-1:BLOCK]
    ):
        raise ValueError("Simulated rollout and local probing disagree")
    return m, x, data, cfg, plan_stats


def fit(a):
    import platform
    import shlex
    from motionlab.data.artifacts import save
    from motionlab.data.feedback import local_policy, train_response, fit_net, augment
    from motionlab.evaluation.metrics import simulate, result
    from motionlab.models import MotorNet

    if (
        a.out is None
        or a.width < 128
        or (a.mode == "nominal" and a.no_feedback)
        or not (np.isfinite(a.scale) and a.scale > 0)
    ):
        raise ValueError("Set a fresh output path and choose a neural fit")
    start = time.perf_counter()
    m, x, data, probe_cfg, plan_stats = load_branches(a.branches)
    visits = []
    if len(set(p.resolve() for p in a.visits)) != len(a.visits):
        raise ValueError("Duplicate visits")
    seen = set()
    for folder in a.visits:
        digest = sha(folder / "branches.npz")
        if digest in seen:
            raise ValueError("Duplicate visit data")
        seen.add(digest)
        data, cfg = augment(
            data,
            probe_cfg,
            folder,
            a.use in ("sensory", "both"),
            a.use in ("dynamics", "both"),
        )
        visits.append(
            dict(steps=cfg["steps"] * 5, visitor=cfg["student"], samples=digest)
        )
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    (out / ".active").touch()
    torch.manual_seed(a.seed)
    inputs = dict(
        source=probe_cfg["trace"],
        data=probe_cfg["samples"],
        physics=provenance(m),
        reset=probe_cfg["initial"],
    )
    inputs["visits"] = visits
    options = json.loads(json.dumps(vars(a), default=str))
    config = dict(
        options=options,
        inputs=inputs,
        revision=revision(),
        environment=dict(
            platform=platform.platform(),
            mujoco=mj.__version__,
            torch=torch.__version__,
            numpy=np.__version__,
        ),
        implementation={
            p: sha(Path(p))
            for p in (
                "motionlab/data/feedback.py",
                "motionlab/experiments/guided.py",
                "motionlab/models/network.py",
            )
        },
    )
    store(out / "config.json", config)
    gains = local_policy(data)
    if a.mode == "nominal":
        net = fit_net(m, data, gains, a.width, a.seed, mode="nominal")
    else:
        prediction = a.mode == "predictive"
        net = train_response(
            m,
            data,
            gains,
            a.width,
            a.seed,
            correct=not a.no_feedback,
            encoded=True,
            whiten=True,
            predictive=prediction,
            residual_forecast=prediction,
            robust_forecast=prediction,
            logit_scale=a.scale,
        )
    train_seconds = time.perf_counter() - start
    path = out / "policy.pt"
    save(
        dict(
            architecture="branch_net",
            mujoco=mj.__version__,
            block=BLOCK,
            period=PERIOD,
            goal=400,
            seed=a.seed,
            mode=a.mode,
            inputs=inputs,
            model=net.state_dict(),
            width=a.width,
            scale=a.scale,
            feedback=not a.no_feedback and a.mode != "nominal",
        ),
        path,
    )
    saved, meta = MotorNet.load(path)
    # No planner, references, or precomputed decisions are passed to evaluation.
    start_eval = time.perf_counter()
    trial = simulate(m, x, saved, meta["block"], meta["period"])
    verdict = result(m, trial, meta["goal"])
    grade = dict(**verdict, wall_s=time.perf_counter() - start_eval)
    write_csv(out / "evaluation.csv", [grade])
    if verdict["success"]:
        np.savez_compressed(out / "native.npz", **trial)
    rec = dict(
        plan_steps=plan_stats["steps"],
        probe_steps=probe_cfg["steps_2ms"],
        visit_steps=sum(e["steps"] for e in visits),
        valid_steps=5 * len(trial["u"]),
        elapsed_s=time.perf_counter() - start,
        train_s=train_seconds,
        metric=grade,
        policy=sha(path),
    )
    store(out / "summary.json", rec)
    (out / "curve.jsonl").write_text(
        json.dumps(
            dict(
                steps=rec["plan_steps"] + rec["probe_steps"] + rec["visit_steps"],
                success=grade["success"],
                peak_mm=grade["physical_prefix_peak_mm"],
                train_s=train_seconds,
            )
        )
        + "\n"
    )
    cmd = [
        "python",
        "train.py",
        "guided",
        "fit",
        str(a.branches),
        "--seed",
        str(a.seed),
        "--scale",
        str(a.scale),
        "--width",
        str(a.width),
        "--mode",
        a.mode,
        "--out",
        str(out),
    ]
    if a.no_feedback:
        cmd.append("--no-feedback")
    if a.visits:
        cmd.extend(["--use", a.use])
        for folder in a.visits:
            cmd.extend(["--visits", str(folder)])
    store(
        out / "decision.json",
        dict(
            closed=True,
            dependencies_checked=True,
            revision=config["revision"],
            command=shlex.join(cmd),
            environment=config["environment"],
            inputs=inputs,
            seed=a.seed,
            decision="review" if verdict["success"] else "reject",
            conclusion="Independent scalar validation passed"
            if verdict["success"]
            else "Strict failure: " + verdict["first_failure"],
            outputs={path.name: rec["policy"]},
            best=path.name,
            protect=[],
        ),
    )
    (out / ".active").unlink()
    print("neural", a.mode, a.scale, a.seed, grade, flush=True)


def load_controller(web, weights):
    from motionlab.models import MotorNet

    net, meta = MotorNet.load(weights)
    m = build()
    x = stand_state(m, standing(m, web, 350))
    if (
        meta.get("inputs", {}).get("physics") != provenance(m)
        or meta["inputs"]["reset"] != hashlib.sha256(x.tobytes()).hexdigest()
        or (meta["block"], meta["period"], meta["goal"]) != (BLOCK, PERIOD, 400)
    ):
        raise ValueError("Policy safety check failed: body or motion task mismatch")
    return m, x, net, meta


def execution_error(seed, sigma, channels, continuous):
    """Keep command errors constant within each 40 ms decision, including a short last block."""
    if seed < 1 or not 0 < sigma < 1 or channels < 1:
        raise ValueError(
            "Diagnostic error requires a positive seed, amplitude, and channel count"
        )
    error = np.zeros((PERIOD, channels))
    rng = np.random.default_rng(seed)
    count = (PERIOD + BLOCK - 1) // BLOCK if continuous else 1
    values = rng.standard_normal((count, channels)) * sigma
    error[: count * BLOCK] = np.repeat(values, BLOCK, axis=0)[:PERIOD]
    return error


def check(a):
    from motionlab.evaluation.metrics import simulate, result
    from motionlab.evaluation.validation import evaluate

    if a.checks < 0 or a.seed < 1 or not 0 < a.sigma < 1:
        raise ValueError("Expected a nonnegative count and a positive diagnostic scale")
    t = time.perf_counter()
    m, x, net, meta = load_controller(a.web, a.weights)
    a.out.mkdir(parents=True, exist_ok=False)
    baseline = simulate(m, x, net, BLOCK, PERIOD)
    np.savez_compressed(a.out / "native.npz", **baseline)
    rows = []

    def record(trial, case, seed):
        rows.append(
            dict(
                test=case,
                seed=seed,
                sigma=a.sigma if case != "clean" else 0.0,
                **result(m, trial, 400),
            )
        )
        write_csv(a.out / "evaluation.csv", rows)

    record(baseline, "clean", 0)
    print("clean", rows[0], flush=True)
    if rows[0]["success"]:
        for seed in range(a.seed, a.seed + a.checks):
            error = execution_error(seed, a.sigma, m.nu, a.continuous)
            live = simulate(m, x, net, BLOCK, PERIOD, error=error)
            # Counterfactual test only. Its outcomes are never training successes.
            playback = (baseline["u"] + error).clip(0, 1)
            static = evaluate(
                dict(initial=x, period=PERIOD), lambda d, s, i: playback[i], 1, m
            )
            if not np.array_equal(
                live["states"][: BLOCK + 1], static["states"][: BLOCK + 1]
            ):
                raise ArithmeticError("Different physical impulse")
            record(live, "live", seed)
            record(static, "playback_control", seed)
            print(
                "continuous" if a.continuous else "pulse",
                seed,
                rows[-2]["success"],
                rows[-1]["success"],
                flush=True,
            )
    store(
        a.out / "summary.json",
        dict(
            weights=sha(a.weights),
            test_steps_2ms=sum(5 * r["attempt_ticks"] for r in rows),
            continuous=a.continuous,
            seed=a.seed,
            checks=a.checks,
            sigma=a.sigma,
            passed=rows[0]["success"],
            elapsed_s=time.perf_counter() - t,
        ),
    )


def refine(a):
    import platform
    import shlex
    from motionlab.data.artifacts import save
    from motionlab.evaluation.metrics import simulate, result
    from motionlab.infra.native import NativeWorld
    from motionlab.models import MotorNet
    from motionlab.models.short_history import Value
    from motionlab.tasks.squat_progress import MotionScore, GOAL
    from motionlab.training.guided_ppo import MuscleActor, sample, fit_value
    from motionlab.training.ppo import optimize, replay

    if (
        a.out is None
        or not 0 < a.sigma < 1
        or not 0 < a.kl < 1
        or min(a.lanes, a.threads, a.updates, a.epochs, a.lr, a.critic_lr) <= 0
    ):
        raise ValueError("Invalid PPO budget, distribution, or output")
    begin = time.perf_counter()
    torch.manual_seed(a.seed)
    m, x, net, meta = load_controller(a.web, a.weights)
    reference = MotionScore(m, a.reference, "350-1-1-1", x) if a.reference else None
    actor = MuscleActor(net)
    critic = Value()
    opt = torch.optim.Adam(actor.parameters(), lr=a.lr)
    vopt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    (out / ".active").touch()
    origins = dict(
        **meta["inputs"],
        parent=sha(a.weights),
        score=reference.hashes if reference else None,
    )
    cfg = dict(
        inputs=origins,
        options=json.loads(json.dumps(vars(a), default=str)),
        revision=revision(),
        environment=dict(
            mujoco=mj.__version__,
            torch=torch.__version__,
            numpy=np.__version__,
            platform=platform.platform(),
        ),
        gamma=0.995,
        gae_lambda=0.95,
        clip=0.2,
        block=BLOCK,
        period=PERIOD,
        implementation={
            p: sha(Path(p))
            for p in (
                "motionlab/training/guided_ppo.py",
                "motionlab/experiments/guided.py",
                "motionlab/training/ppo.py",
                "motionlab/tasks/squat_progress.py",
            )
        },
    )
    store(out / "config.json", cfg)
    world = NativeWorld(m, a.lanes, a.threads)
    evals = []
    times = dict(
        setup=time.perf_counter() - begin, sampling=0.0, ppo=0.0, evaluation=0.0
    )

    def test(net, iteration):
        start = time.perf_counter()
        trial = simulate(m, x, net, BLOCK, PERIOD)
        grade = result(m, trial, GOAL)
        evals.append(dict(update=iteration, **grade))
        write_csv(out / "evaluation.csv", evals)
        if iteration == a.updates and grade["success"]:
            np.savez_compressed(out / "native.npz", **trial)
        print(
            "strict",
            iteration,
            grade["success"],
            round(grade["physical_prefix_peak_mm"], 3),
            grade["uninterrupted_ticks"],
            grade["first_failure"],
            flush=True,
        )
        times["evaluation"] += time.perf_counter() - start

    total = accepted = 0
    try:
        test(net, 0)
        with (out / "curve.jsonl").open("x") as fp:
            for i in range(1, a.updates + 1):
                tic = time.perf_counter()
                batch, values, log = sample(
                    actor, critic, world, x, reference, a.seed + 7919 * i, a.sigma
                )
                log["sample_s"] = time.perf_counter() - tic
                times["sampling"] += log["sample_s"]
                tic = time.perf_counter()
                before = replay(actor, batch, grad=False)
                if before[1].abs().item() > 1e-12:
                    raise ArithmeticError("Policy probability mismatch at collection")
                commit = optimize(actor, opt, batch, epochs=a.epochs, max_kl=a.kl)
                loss, post = fit_value(critic, vopt, values, a.epochs)
                log.update(
                    update=i,
                    value_loss=loss,
                    post_value_loss=post,
                    initial_kl=float(before[1]),
                    **commit,
                )
                total += log["steps"]
                accepted += commit["epochs_accepted"]
                log["ppo_s"] = time.perf_counter() - tic
                times["ppo"] += log["ppo_s"]
                print(
                    "PPO",
                    i,
                    "hits",
                    log["hits"],
                    "/",
                    log["completed"],
                    "KL",
                    round(log["kl"], 6),
                    "steps",
                    log["epochs_accepted"],
                    "seconds",
                    round(log["sample_s"] + log["ppo_s"], 2),
                    flush=True,
                )
                if i == a.updates:
                    path = out / "policy.pt"
                    save(
                        dict(
                            meta,
                            model=net.state_dict(),
                            ppo=dict(update=i, origin=origins["parent"], seed=a.seed),
                        ),
                        path,
                    )
                    restored, _ = MotorNet.load(path)
                    if any(
                        not torch.equal(weight, restored.state_dict()[k])
                        for k, weight in net.state_dict().items()
                    ):
                        raise ArithmeticError("Inexact deployment snapshot")
                    test(restored, i)
                elif i == 1 or i % 4 == 0:
                    test(net, i)
                log["elapsed_s"] = time.perf_counter() - begin
                print(json.dumps(log, allow_nan=False), file=fp, flush=True)
    finally:
        world.close()
    if total != a.lanes * a.updates * PERIOD * 5:
        raise ArithmeticError("Physical budget error")
    keep = bool(evals[-1]["success"] and accepted)
    digest = sha(path)
    store(
        out / "summary.json",
        dict(
            steps=total,
            accepted=accepted,
            success=evals[-1]["success"],
            elapsed_s=time.perf_counter() - begin,
            timing=times,
            policy=digest,
        ),
    )
    cmd = ["python", "train.py", "guided", "refine", str(a.web), str(a.weights)]
    for k, v in vars(a).items():
        if k not in ("task", "stage", "web", "weights") and v is not None:
            cmd.extend(["--" + k.replace("_", "-"), str(v)])
    store(
        out / "decision.json",
        dict(
            closed=True,
            dependencies_checked=True,
            revision=cfg["revision"],
            command=shlex.join(cmd),
            environment=cfg["environment"],
            seed=a.seed,
            inputs=origins,
            decision="review" if keep else "reject",
            conclusion="Refined policy passed; compare against unrefined policy"
            if keep
            else "No validated updated policy",
            best=path.name,
            outputs={path.name: digest},
            protect=[],
        ),
    )
    (out / ".active").unlink()
