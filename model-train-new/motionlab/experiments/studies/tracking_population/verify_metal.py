"""Short, in-memory engineering comparison. No policy or samples are retained."""

import argparse
import json
import torch
from motionlab.experiments.tracking import Library, Session, arguments, settings
from motionlab.experiments.decision_tracking import Landmarks, NativeWorld, TRACK
from motionlab.infra.policy_execution import HeadExecution
from motionlab.tasks.tracking_rules import TrackingRules
from motionlab.tasks.tracking import Targets
from motionlab.training.tracking_rollout import rollout
from motionlab.training import window_ppo
from time import perf_counter
from .run import REFERENCES, OPTIONS


def run():
    torch.set_num_threads(4)
    p = argparse.ArgumentParser()
    arguments(p)
    opts = p.parse_args([REFERENCES, "unwritten", *OPTIONS])
    a = settings(opts)
    lib = Library(opts.library, opts.donor, a)
    world = NativeWorld(
        lib.unique[0], a.lanes, a.threads, subjects=(lib.unique, lib.ids)
    )
    try:
        reader = Landmarks(world, TRACK, ("sacrum", "lumbar1"))
        weight = torch.as_tensor(lib.weight, dtype=world.dtype)
        rows = []
        for fast in (False, True):
            s = Session(lib, a, "cpu")
            ex = HeadExecution(s.policy, "mps", a.microbatch, metal_attention=fast)
            starts = lib.sample(s.mix, s.rng, a.standing)

            def sample():
                plan = Targets(
                    world, lib.clips, starts, 4, clock=lib.clock, subframes=True
                )
                return rollout(
                    s.policy,
                    reader,
                    plan,
                    weight,
                    rng=s.white,
                    lattice=s.lattice,
                    latent_rng=s.latent_rng,
                    rules=TrackingRules(True, True, True),
                    execution=ex,
                ).batch

            t = perf_counter()
            b = sample()
            sampling = perf_counter() - t
            if not fast:
                base = b
                part = window_ppo.prepare(s.policy, b)
            else:
                for attr in ("duration", "terminal"):
                    assert torch.equal(getattr(base, attr), getattr(b, attr)), attr
                errors = {
                    k: (getattr(base, k) - getattr(b, k)).abs().max().item()
                    for k in ("issued", "value", "reward")
                }
                print(json.dumps(dict(max_abs=errors)), flush=True)
                if max(errors.values()) > 1e-4:
                    raise RuntimeError("Physical pilot mismatch")
            t = perf_counter()
            result = window_ppo.update(s.ppo, [part], ex, s.lattice, a.epochs)
            elapsed = perf_counter() - t
            rows.append(result)
            print(
                json.dumps(
                    dict(tiled=fast, sample_s=sampling, update_s=elapsed, **result)
                ),
                flush=True,
            )
        assert rows[0]["scales"] == rows[1]["scales"]
        for k in ("joint_kl", "value_after", "lattice_share_after"):
            assert abs(rows[0][k] - rows[1][k]) < 1e-5, k
    finally:
        world.close()


if __name__ == "__main__":
    run()
