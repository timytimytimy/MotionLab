"""Matched-budget on-policy comparison with and without multi-horizon supervision."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from motionlab.body.physics import mj, model
from motionlab.experiments.studies._shared.cycle_plan import CANDIDATES, load_policy
from motionlab.experiments.studies._shared.environment import Batch
from motionlab.experiments.studies._shared.exploration import (
    Exploration,
    matched_scale,
)
from motionlab.experiments.studies._shared.network import Agent, synergy
from motionlab.experiments.studies._shared.optim import assess, collect, update
from motionlab.experiments.studies.tracking.learn import save_log, tensor_web


def reset_pool(raw, duration):
    """Optionally isolate one movement duration without changing policy inputs."""
    if duration is None:
        return raw
    clips = raw["train_clips"][raw["reset_ref"][:, 0]]
    use = clips[:, 1] == duration
    if not np.array_equal(np.unique(clips[use, 0]), np.unique(clips[:, 0])):
        raise ValueError("Missing movement duration for one or more training goals")
    return raw | {key: raw[key][use] for key in ("reset", "reset_ref")}


def train(
    root,
    updates,
    seed,
    goal,
    control,
    warm_only,
    tracking=False,
    duration=None,
    trial=None,
    factorial=None,
    depth=None,
    skill=None,
    mix=None,
    cycle=None,
    threads=0,
):
    start = time.monotonic()
    torch.manual_seed(seed)
    out = root / "control" if control else (root / "warm_only" if warm_only else root)
    if tracking:
        tracking = "tracking" if tracking is True else tracking
        if tracking not in ("tracking", "broad", "direction", "sign"):
            raise ValueError("Unknown tracking profile")
        out = root / tracking
    flags = CANDIDATES[cycle] if cycle else {}
    if cycle:
        mix = "pulse"
    coach = exploration = None
    mode = "independent"
    if factorial or depth or skill:
        from motionlab.experiments.studies._shared.coach import Coach

        tracking = "sign"
        out = root / (factorial or depth or skill)
        coach = Coach("C", 20, anticipate=factorial in ("B", "D"))
    if mix:
        from motionlab.experiments.studies._shared.mix_plan import RECIPES, manifest
        from motionlab.experiments.studies._shared.recipe import MixCoach, sampler

        if duration is not None or goal != 160:
            raise ValueError(
                "Paired ablations require all training tempos and the 160 mm checkpoint test"
            )
        out = root / (cycle or mix)
        config = RECIPES[mix]
        coach = MixCoach(config, 20)
        tracking = "sign"
        mode = "mixture" if mix != "base" else "independent"
    if depth and (updates % 5 != 0 or duration is not None):
        raise ValueError("Depth sampling needs whole five-update blocks and all tempos")
    if trial:
        tracking = "sign"
        out = root / trial
        if trial in {"B", "C", "D", "joint"}:
            from motionlab.experiments.studies._shared.coach import Coach

            coach = Coach("D" if trial == "joint" else trial, 20)
        if trial in {"persist", "matched", "dynamic", "combined", "joint"}:
            mode = "combined" if trial == "joint" else trial
            exploration = Exploration(mode, seed + 107)
    out.mkdir(exist_ok=True)
    if (out / "final.pt").exists() or (
        (out / "train.jsonl").exists()
        and any(
            json.loads(l)["phase"] == "ppo"
            for l in (out / "train.jsonl").read_text().splitlines()
        )
    ):
        raise FileExistsError("start a fresh run")
    raw = dict(np.load(root / "web.npz", allow_pickle=False))
    web = tensor_web(raw)
    m = model()
    net = Agent(synergy(m, raw["stand"]))
    initial = root / ("initial.pt" if control else "warm.pt")
    if depth:
        initial = root / "initial.pt"
    net.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True))
    if trial == "matched":
        # Only the exploration scale changes, leaving the mean and critic intact.
        with torch.no_grad():
            net.log_std.add_(np.log(matched_scale()))
    shared = skill in ("C", "D") or mix is not None
    if shared:
        from motionlab.experiments.studies._shared.bilateral import SharedAgent

        net = SharedAgent(m, net)
    head = [*net.action.parameters(), *net.coordination.parameters()]
    if shared:
        head.extend(net.legs.parameters())
    others = [p for p in net.parameters() if all(p is not v for v in head)]
    opt = torch.optim.Adam(
        [{"params": head, "lr": 1.2e-4}, {"params": others, "lr": 3e-4}], eps=1e-5
    )
    credit = None
    if skill in ("B", "D"):
        from motionlab.experiments.studies._shared.credit import DescentCredit

        credit = DescentCredit(20)
    if mix:
        if config.expert:
            from motionlab.experiments.studies._shared.braking_credit import (
                BrakingCredit,
            )

            credit = BrakingCredit(m, 20)
        exploration = sampler(m, mix, seed + 107, 20)
        (out / "recipe.json").write_text(json.dumps(manifest(mix), indent=2))
    env = Batch(
        m,
        reset_pool(raw, duration),
        seed + 10,
        tracking=tracking,
        coach=coach,
        credit=credit,
        threads=threads,
        **flags,
    )
    branches = None
    if factorial in ("C", "D"):
        from motionlab.experiments.studies._shared.branches import BranchLearning

        branches = BranchLearning(m, raw, seed + 822)
    if depth in ("first", "layer"):
        from motionlab.experiments.studies._shared.depth_search import DepthSearch

        branches = DepthSearch(m, raw, seed + 822, depth)
    rng = torch.Generator().manual_seed(seed + 13)
    history = []
    checkpoint_period = 5 if depth else 4
    for j in range(1, updates + 1):
        horizon = branches.prepare(net, j) if depth and branches else 64
        collect_start = time.monotonic()
        data, metrics = collect(
            net,
            env,
            horizon,
            rng,
            exploration,
            branches.fork if branches and not depth else None,
        )
        if cycle:
            metrics["sample_s"] = time.monotonic() - collect_start
            metrics["factors"] = flags
            if env.archive is not None:
                metrics["archive"] = env.archive.stats()
        if branches:
            branches.search_once(net)
        if coach is not None:
            if mix and coach.turn_events:
                metrics["standing_events"] = coach.turn_events.copy()
                coach.turn_events.clear()
            next_roles = coach.roles()
            if next_roles is not None:
                env.role[:] = next_roles
            if coach.level != "B":
                metrics["turn_audit"] = {k: v.tolist() for k, v in coach.audit.items()}
            metrics["next_roles"] = np.bincount(env.role, minlength=5).tolist()
        update_start = time.monotonic()
        stat = update(
            net,
            opt,
            data,
            web,
            not (control or warm_only),
            rng,
            branches.targets() if branches else None,
        )
        if cycle:
            metrics["update_s"] = time.monotonic() - update_start
        if branches:
            metrics["branch"] = branches.check_update(net)
        policy_steps = env.physical_steps // 5
        branch_steps = branches.steps if branches else 0
        approach = branches.approach_steps if depth and branches else 0
        total = policy_steps + branch_steps + approach
        # Charge all five 100-step trajectories when simulated, never later.
        prepaid = (-j % 5) * 100 if approach else 0
        if total != j * 1280 + prepaid:
            raise RuntimeError("Mismatched simulation budget")
        if branches:
            metrics.update(on_policy_steps=policy_steps, branch_steps=branch_steps)
            if depth:
                metrics["approach_steps"] = approach
        elapsed = time.monotonic() - start
        save_log(
            out,
            phase="ppo",
            step=total,
            update=j,
            elapsed_s=elapsed,
            starts=env.count.tolist(),
            **stat,
            **metrics,
        )
        if j % checkpoint_period == 0 or j == updates:
            path = out / ("final.pt" if j == updates else f"step{j}.pt")
            checkpoint = net.state_dict()
            if cycle:
                checkpoint = {"cycle": cycle, "factors": flags, "policy": checkpoint}
            torch.save(checkpoint, path)
            reload = Agent(net.q)
            if shared:
                reload = SharedAgent(m, reload)
            load_policy(reload, path, cycle)
            res = assess(reload, m, raw, goal, out, path.stem)
            history.append(dict(step=total, **res))
    if env.native is not None:
        env.native.close()
    print("training seconds", time.monotonic() - start, flush=True)
    (out / "summary.json").write_text(
        json.dumps(
            {
                "steps": total,
                "seconds": time.monotonic() - start,
                "updates": updates,
                "seed": seed,
                "control": control,
                "warm_only": warm_only,
                "tracking": bool(tracking),
                "profile": tracking or "base",
                "mujoco": mj.__version__,
                "duration": duration,
                "trial": trial,
                "factorial": factorial,
                "depth": depth,
                "skill": skill,
                "cycle": cycle,
                "factors": flags,
                "threads": threads,
                "recipe": manifest(mix) if mix else None,
                "parameters": sum(p.numel() for p in net.parameters()),
                "exploration": mode,
                "evals": history,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--goal", type=int, default=160)
    parser.add_argument(
        "--duration", type=int, help="Select a reset clip duration in 10 ms steps"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--depth", choices=["base", "first", "layer"])
    from motionlab.experiments.studies._shared.mix_plan import RECIPES

    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="0 for serial Python, positive for native CPU lanes",
    )
    group.add_argument("--cycle", choices=tuple(CANDIDATES))
    group.add_argument("--mix", choices=tuple(RECIPES))
    group.add_argument("--skill", choices=list("ABCD"))
    group.add_argument("--factorial", choices=list("ABCD"))
    group.add_argument(
        "--trial",
        choices=["B", "C", "D", "persist", "matched", "dynamic", "combined", "joint"],
    )
    group.add_argument("--control", action="store_true")
    group.add_argument("--warm-only", action="store_true")
    for flag, profile, help_text in [
        ("--tracking", "tracking", "Gaussian joint angle similarity"),
        ("--broad-tracking", "broad", "Wider joint angle similarity"),
        (
            "--direction",
            "direction",
            "Direction with progress, change and pose bonuses",
        ),
        (
            "--direction-only",
            "sign",
            "Only match which way each joint moves at this instant",
        ),
    ]:
        group.add_argument(
            flag, dest="tracking", action="store_const", const=profile, help=help_text
        )
    torch.set_num_threads(1)
    train(**vars(parser.parse_args()))
