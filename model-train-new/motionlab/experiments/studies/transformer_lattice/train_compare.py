"""Local equal-physics comparison of exploration laws on the tracking expert.

Use the main rollout, PPO and native evaluator. Each arm starts from the same
random network. Use one native lane at a time to charge exact 10 ms intervals.
The final incomplete action gets no synthetic reward. If it hits a genuine
failure within budget the production rollout includes it normally.
"""

import argparse
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from motionlab.evaluation.atg_preview import TRACK
from motionlab.evaluation.tracking import assess
from motionlab.experiments.tracking import (
    BOUND,
    Library,
    Session,
    arguments,
    settings,
    strict_terminal_mask,
    verify_snapshot,
)
from motionlab.experiments.workspace import workdir
from motionlab.infra.landmarks import Landmarks
from motionlab.infra.native import NativeWorld
from motionlab.infra.storage import digest
from motionlab.models.body_transformer import BodyTransformer
from motionlab.tasks.tracking import PHASES, Targets
from motionlab.training.actor_critic import Sequence
from motionlab.training.tracking_rollout import rollout
from .screen import LIBRARY, DONOR, describe

# Standard deviation, variance share, shared-vector period, center decoder rows.
ARMS = {
    "A": (0.02, 0.0, 1, False),
    "B": (0.10, 0.0, 1, False),
    "C": (0.10, 0.5, 1, False),
    "D": (0.10, 0.5, 4, False),
    "E": (0.10, 0.5, 1, True),
    "F": (0.10, 0.5, 4, True),
}


class BudgetEnd(Exception):
    """No next native interval. A partial live action cannot be scored."""


class BudgetWorld(NativeWorld):
    def step(self, u, *, active=None):
        if active is None or self.lanes != 1:
            raise ValueError("Expected a single native training lane")
        if active[0]:
            if self.left == 0:
                raise BudgetEnd
            self.left -= 1
        return super().step(u, active=active)


def pack(items):
    """Batch independent prefixes without connecting histories or bootstrap values."""

    def pad(parts):
        return pad_sequence([p[:, 0] for p in parts])

    if not items or any(
        b.lattice != items[0].lattice or b.state.shape[1] != 1 for b in items
    ):
        raise ValueError("Need single-lane paths from the same sampler")
    values = {}
    for key in fields(Sequence):
        name = key.name
        parts = [getattr(b, name) for b in items]
        if name == "context":
            goal, *static = zip(*parts, strict=True)
            values[name] = (pad(goal), *(torch.cat(p) for p in static))
        elif name == "bootstrap":
            values[name] = torch.cat(parts)
        elif name == "lattice_log":
            reference = parts[0] or {}
            for item in parts[1:]:
                other = item or {}
                if reference.keys() != other.keys() or any(
                    not torch.equal(v, other[k]) for k, v in reference.items()
                ):
                    raise ValueError("Different Lattice scales in a single PPO batch")
            values[name] = parts[0]
        elif name == "lattice" or parts[0] is None:
            values[name] = parts[0]
        else:
            values[name] = pad(parts)
    return Sequence(**values)


def actor_hash(model):
    digestor = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digestor.update(name.encode())
        digestor.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digestor.hexdigest()


def update(live, lib, readers, ticks):
    start = perf_counter()
    args = live.args
    # Independent of previous episode lengths. Same stream, start and noise
    # for trial i in each arm, including when previous trials ended early.
    stream = np.random.SeedSequence([args.seed, live.step, 78])
    deck = np.random.default_rng(stream)
    queue = []
    left = ticks
    items, details = [], []
    while left:
        if not queue:
            queue = list(reversed(lib.sample(live.mix, deck, False)))
        s = queue.pop()
        reader = readers[id(lib.models[s.clip])]
        world = reader.world
        world.left = left
        key = int(
            np.random.SeedSequence(
                [args.seed, live.step, len(items), 78]
            ).generate_state(1)[0]
        )
        plan = Targets(world, lib.clips, [s], max(1, min(args.horizon, left // 4)))
        weight = torch.tensor(
            [-world.m.opt.gravity[2] * world.m.body_subtreemass[1]], dtype=world.dtype
        )
        complete = True
        try:
            sample = rollout(
                live.policy,
                reader,
                plan,
                weight,
                rng=torch.Generator().manual_seed(key),
                lattice=live.lattice,
                latent_rng=torch.Generator().manual_seed(key + 1),
            )
        except BudgetEnd:
            if not 0 < left < 4:
                raise
            complete = False
        row = dict(
            step=live.step + 1,
            index=len(items),
            slot=lib.rows[s.clip]["case"]["slot"],
            phase=PHASES[s.phase],
            frame=s.step,
            key=key,
            ticks=left - world.left,
            censored=not complete,
        )
        details.append(row)
        left = world.left
        if not complete:
            break
        b = sample.batch
        row.update(
            failed=bool(strict_terminal_mask(sample)[0]),
            reward=float(b.reward.sum()),
            tracked=int((b.duration > 0).sum()) - int(strict_terminal_mask(sample)[0]),
            score=float(sample.matches.sum()),
        )
        items.append(b)
    batch = pack(items)
    counted = int(4 * batch.duration.sum())
    tail = sum(r["ticks"] for r in details if r["censored"])
    if counted + tail != ticks or left or not 0 <= tail < 4:
        raise RuntimeError("Mismatched native step accounting")
    t1 = perf_counter()
    stats = live.ppo.update(batch, args.epochs)
    t2 = perf_counter()
    live.step += 1
    result = dict(
        step=live.step,
        attempts=len(items),
        physical_substeps=ticks * 5,
        credited_substeps=counted * 5,
        live_tail_substeps=tail * 5,
        tracked=sum(r.get("tracked", 0) for r in details),
        first_pass=sum(r.get("tracked", 0) > 0 for r in details),
        match_sum=sum(r.get("score", 0.0) for r in details),
        rollout_s=t1 - start,
        update_s=t2 - t1,
        **stats,
    )
    live.history.append(result)
    return result, details


def options(label, seed, out, updates, epochs):
    parser = argparse.ArgumentParser()
    arguments(parser)
    sigma, share, period, center = ARMS[label]
    cmd = [
        str(LIBRARY),
        str(out),
        "--updates",
        str(updates),
        "--seed",
        str(seed),
        "--sigma",
        str(sigma),
        "--no-adaptive",
        "--epochs",
        str(epochs),
        "--horizon",
        "4",
        "--threads",
        "1",
        "--device",
        "native",
    ]
    if share:
        cmd.extend(["--lattice-share", str(share), "--lattice-period", str(period)])
        if center:
            cmd.append("--lattice-center")
    return settings(parser.parse_args(cmd))


def evaluate(actor, lib):
    return [assess(actor, m, r) for m, r in zip(lib.models, lib.clips, strict=True)]


def run_arm(opts, out):
    torch.set_num_threads(1)
    timer = perf_counter()
    args = options(opts.arm, opts.seed, out, opts.updates, opts.epochs)
    with workdir(out, peak=BOUND) as run:
        lib = Library(LIBRARY, DONOR, args)
        live = Session(lib, args, torch.device("cpu"))
        config = describe(lib, opts.seed)
        config.update(
            arm=opts.arm,
            updates=opts.updates,
            options=vars(args),
            tick_budget=opts.ticks,
            initial=actor_hash(live.policy.actor),
            recipe=digest(LIBRARY / "recipe.json"),
            invocation=sys.argv[1:],
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
        )
        run.json("config.json", config)
        run.csv("qualification.csv", lib.log)
        before = evaluate(live.policy.actor.eval(), lib)
        live.policy.train()
        run.csv("before-native.csv", before)
        preparation = perf_counter() - timer
        readers = {}
        trials = []
        try:
            for model in lib.unique:
                world = BudgetWorld(model, 1, 1)
                readers[id(model)] = Landmarks(world, TRACK, ("sacrum", "lumbar1"))
            for _ in range(opts.updates):
                rec, rows = update(live, lib, readers, opts.ticks)
                run.event("ppo", **rec)
                trials.extend(rows)
                print(opts.arm, opts.seed, json.dumps(rec), flush=True)
        finally:
            for reader in readers.values():
                reader.world.close()
        run.csv("attempts.csv", trials)

        def checked(path):
            saved = torch.load(path, map_location="cpu", weights_only=True)
            verify_snapshot(saved, config, live, lib, torch.device("cpu"))

        run.disk.publish(
            "policy.pt",
            BOUND,
            lambda f: torch.save(live.record(config), f),
            validate=checked,
        )
        target = run.root / "policy.pt"
        snapshot = torch.load(target, map_location="cpu", weights_only=True)
        restored = BodyTransformer.restore(snapshot["policy"]["actor"]).eval()
        t = perf_counter()
        final = evaluate(restored, lib)
        run.csv("evaluation.csv", final)
        native = perf_counter() - t
        curve = "".join(
            json.dumps(r, allow_nan=False) + "\n" for r in live.history
        ).encode()
        run.disk.publish("curve.jsonl", len(curve), lambda f: f.write(curve))
        summary = dict(
            policy=digest(target),
            arm=opts.arm,
            seed=opts.seed,
            actor=actor_hash(restored),
            init=config["initial"],
            prepare_s=preparation,
            native_s=native,
            wall_s=perf_counter() - timer,
            n=len(final),
            before40=sum(r["valid_ticks"] >= 4 for r in before),
            after40=sum(r["valid_ticks"] >= 4 for r in final),
            full=sum(r["full_period"] for r in final),
            atg=sum(r["historic_atg"] for r in final),
            native_steps=5 * sum(r["ticks"] for r in before + final),
            verified=True,
            **{
                k: sum(r[k] for r in live.history)
                for k in (
                    "physical_substeps",
                    "credited_substeps",
                    "attempts",
                    "accepted",
                    "tracked",
                    "decisions",
                    "rollout_s",
                    "update_s",
                )
            },
        )
        run.json("summary.json", summary)
        print("finished", json.dumps(summary), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("seed", type=int)
    p.add_argument("--ticks", type=int, default=80)
    p.add_argument("--updates", type=int, default=4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--out", type=Path, default=os.getenv("EXPERIMENT_OUT"))
    a = p.parse_args()
    if a.ticks < 8 or a.out is None:
        p.error("Provide an output directory and at least 8 ticks")
    run_arm(a, a.out)


if __name__ == "__main__":
    main()
