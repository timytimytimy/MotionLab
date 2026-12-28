"""Single-body, from-scratch short-history PPO. No student or policy input."""

from pathlib import Path
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import time

import numpy as np
import torch

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import mj
from motionlab.body.subjects import build, standing
from motionlab.data.artifacts import save, sha, store, write_csv
from motionlab.evaluation.metrics import result
from motionlab.evaluation.validation import evaluate
from motionlab.experiments.settings import defaults, ROOT
from motionlab.infra.native import NativeWorld
from motionlab.models.short_history import ShortHistoryActor, Value
from motionlab.tasks.squat_observation import IndependentController
from motionlab.tasks.squat_progress import BLOCK, GOAL, PERIOD, MotionScore
from motionlab.training.online import Online
from motionlab.training.squat_rollout import SquatRollout


def arguments(parser):
    parser.add_argument("web", type=Path)
    parser.add_argument("--out", type=Path, default=os.environ.get("EXPERIMENT_OUT"))
    parser.add_argument(
        "--reference", type=Path, help="Verified standard-body states for reward only"
    )
    parser.add_argument("--init", choices=("static", "uniform"), default="static")
    parser.add_argument("--mapping", choices=("logit", "tangent"), default="logit")
    for name, v in defaults["scratch"].items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(v), default=v)


def fingerprint(model):
    return hashlib.sha256(
        b"".join(t.detach().numpy().tobytes() for t in model.parameters())
    ).hexdigest()


def certify(m, x, actor, update, steps):
    start = time.perf_counter()
    ctrl = IndependentController(m, x, actor)
    run = evaluate(
        dict(initial=x, period=PERIOD), ctrl, reps=1, m=m, observe_contact=ctrl.contact
    )
    r = result(m, run, GOAL)
    ok = r["uninterrupted_ticks"]
    z = run["metrics"][:ok, 2]
    speed = np.diff(z, prepend=0) * 100 if len(z) else np.empty(0)
    i = int(z.argmax()) if len(z) else 0
    return dict(
        update=update,
        steps=steps,
        **r,
        rise_mm=max(0.0, z[i] - z[i:].min()) if len(z) else 0.0,
        last_speed_mm_s=speed[-1] if len(speed) else "",
        bottom_support_N=run["loads"][i, :, :2].sum(1).mean() if len(z) else "",
        peak_speed_mm_s=speed.max() if len(z) else "",
        wall_s=time.perf_counter() - start,
    )


def revision():
    r = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        )
        if (ROOT.parent / ".git").exists()
        else None
    )
    return r.stdout.strip() if r and r.returncode == 0 else "export"


def command(args):
    # Resolve options from the parsed experiment, including programmatic invocations.
    argv = [
        "python",
        "train.py",
        "scratch",
        str(args.web),
        "--out",
        str(args.out),
        "--init",
        args.init,
        "--mapping",
        args.mapping,
    ]
    if args.reference:
        argv.extend(["--reference", str(args.reference)])
    for key in defaults["scratch"]:
        argv.extend(["--" + key.replace("_", "-"), str(getattr(args, key))])
    return shlex.join(argv)


def run(args):
    t = time.perf_counter()
    if args.out is None or any(
        not np.isfinite(getattr(args, k)) or getattr(args, k) <= 0
        for k in defaults["scratch"]
    ):
        raise ValueError(
            "Provide a fresh --out, positive budgets and positive distribution parameters"
        )
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / ".active").touch()
    torch.set_num_threads(min(3, args.threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    m = build()
    x = stand_state(m, standing(m, args.web, 350))
    actor = ShortHistoryActor(args.sigma, mapping=args.mapping)
    if args.init == "static":
        actor.initialize_stance(x[-m.na :])
    critic = Value()
    algo = Online(
        actor,
        critic,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        epochs=args.epochs,
        max_kl=args.max_kl,
    )
    ref = MotionScore(m, args.reference, "350-1-1-1", x) if args.reference else None
    batch = args.lanes * args.intervals * BLOCK
    inputs = dict(
        reset=hashlib.sha256(x.tobytes()).hexdigest(),
        reference=ref.hashes if ref else None,
        actor=fingerprint(actor),
        critic=fingerprint(critic),
        case="350-1-1-1",
    )
    # Only fingerprint loaded code and the direct physical/data dependencies.
    paths = {
        ROOT / "configs/defaults.toml",
        ROOT / "motionlab/body/omit.txt",
        ROOT / "motionlab/infra/native_batch.c",
        ROOT / "train.py",
    }
    for name, module in tuple(sys.modules.items()):
        if name.startswith("motionlab.") and getattr(module, "__file__", None):
            filename = Path(module.__file__).resolve()
            if filename.is_relative_to(ROOT):
                paths.add(filename)
    sources = {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}
    env = dict(
        platform=platform.platform(),
        mujoco=mj.__version__,
        torch=torch.__version__,
        numpy=np.__version__,
    )
    config = dict(
        options={
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        inputs=inputs,
        environment=env,
        revision=revision(),
        source_hashes=sources,
        engine="native",
        steps_per_update=batch * 5,
        bootstrap="GAE",
        gamma=0.995,
        gae_lambda=0.95,
        clip=0.2,
        beta=0.001,
        goal_mm=GOAL,
        tick_s=0.01,
        physics_s=m.opt.timestep,
        period=PERIOD,
    )
    store(out / "config.json", config)
    world = NativeWorld(m, args.lanes, args.threads)
    reports = []
    weights = {}
    times = dict(setup=0.0, sampling=0.0, ppo=0.0, evaluation=0.0, publication=0.0)

    def evaluate_now(i, policy):
        record = certify(m, x, policy, i, stream.spent * 5)
        reports.append(record)
        write_csv(out / "evaluation.csv", reports)
        print(
            "native",
            i,
            "peak",
            record["physical_prefix_peak_mm"],
            "valid",
            record["uninterrupted_ticks"],
            "success",
            record["success"],
            record["first_failure"],
            flush=True,
        )
        times["evaluation"] += record["wall_s"]

    try:
        stream = SquatRollout(world, x, ref, args.seed)
        times["setup"] = time.perf_counter() - t
        evaluate_now(0, actor)
        with (out / "curve.jsonl").open("x") as log:
            for i in range(1, args.updates + 1):
                tic = time.perf_counter()
                data, row = stream.collect(
                    actor, critic, i * batch, final=i == args.updates
                )
                row.update(update=i, sample_s=time.perf_counter() - tic)
                toc = time.perf_counter()
                row.update(algo.update(data))
                del data
                row["ppo_s"] = time.perf_counter() - toc
                times["sampling"] += row["sample_s"]
                times["ppo"] += row["ppo_s"]
                print(
                    i,
                    "steps",
                    row["steps"],
                    "sample/ppo",
                    round(row["sample_s"], 2),
                    round(row["ppo_s"], 2),
                    "attempts/hits",
                    row["attempts"],
                    row["hits"],
                    "max mm",
                    round(row.get("max_peak_mm", 0), 1),
                    "KL",
                    round(row["kl"], 5),
                    flush=True,
                )
                if i in (4, 8, 16, args.updates):
                    tic = time.perf_counter()
                    path = out / ("policy.pt" if i == args.updates else f"step{i}.pt")
                    save(
                        dict(
                            actor=actor.state_dict(),
                            architecture="short_history_v1",
                            mapping=args.mapping,
                            update=i,
                            inputs=inputs,
                        ),
                        path,
                    )
                    weights[path.name] = sha(path)
                    saved = torch.load(path, weights_only=True, map_location="cpu")
                    restored = ShortHistoryActor(mapping=saved.get("mapping", "logit"))
                    restored.load_state_dict(saved["actor"])
                    if fingerprint(actor) != fingerprint(restored):
                        raise RuntimeError("Saved policy changed")
                    times["publication"] += time.perf_counter() - tic
                    evaluate_now(i, restored)
                row["elapsed_s"] = time.perf_counter() - t
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
        if stream.spent != batch * args.updates:
            raise ArithmeticError("Incorrect physical budget")
    finally:
        world.close()
    wins = [r["update"] for r in reports if r["success"]]
    store(
        out / "summary.json",
        dict(
            policy=weights["policy.pt"],
            steps=stream.spent * 5,
            success_updates=wins,
            elapsed_s=time.perf_counter() - t,
            timing=times,
        ),
    )
    store(
        out / "decision.json",
        dict(
            closed=True,
            dependencies_checked=True,
            revision=config["revision"],
            command=command(args),
            environment=env,
            inputs=inputs,
            seed=args.seed,
            decision="review" if wins else "reject",
            conclusion=f"Native successes at {wins}; deployment only, no continuation or dependents.",
            outputs=weights,
            protect=[],
        ),
    )
    (out / ".active").unlink()
