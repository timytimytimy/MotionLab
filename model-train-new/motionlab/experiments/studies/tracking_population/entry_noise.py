"""Matched draws from the real actor and Lattice. No fitting or search."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from motionlab.experiments.tracking import Library
from motionlab.infra.storage import digest
from motionlab.tasks.tracking_rules import TrackingRules
from motionlab.training.output_lattice import OutputLattice
from motionlab.training.tracking_rollout import rollout

from .collect import check, number, save
from .entry import JointTrace, audit_history, inputs
from .entry_support import independent
from .run import INPUTS, REFERENCES
from .stages import frozen

BATCH = 32
BLOCKS = 2


@torch.no_grad()
def noisy(net, model, ref, step, *, zero=True):
    slot = int(ref.row["case"]["slot"])
    world = JointTrace(model, BATCH)
    try:
        reader, plan = inputs(world, ref, [ref.standing] * BATCH, 2)
        weight = torch.full(
            (BATCH,),
            float(-model.opt.gravity[2] * model.body_subtreemass[1]),
            dtype=world.dtype,
        )
        # New streams for this audit. Reuse each pair at each checkpoint.
        base = 82100 + 2 * slot
        white = torch.Generator().manual_seed(base)
        latent = torch.Generator().manual_seed(base + 1)
        rules = TrackingRules(zero=zero, marker_stop=True, terminal_score=True)
        for block in range(BLOCKS):
            ep = rollout(
                net,
                reader,
                plan,
                weight,
                rng=white,
                latent_rng=latent,
                lattice=OutputLattice(),
                rules=rules,
            )
            check(
                ep.batch.duration.shape == (2, BATCH)
                and bool((ep.batch.duration == 1).all()),
                "Partial noise window. Preserve the actual prefix.",
            )
            state = rules.initial(plan.initial, model.na)[0].numpy()
            command = ep.batch.issued[0].double().numpy()
            q = independent(model, state, command[0], world.idx)
            history = world.history()
            qknees = np.degrees(q[:, world.knee_col])
            err = float(
                np.abs(qknees - history.knees[:4, 0].reshape(-1, 2).numpy()).max()
            )
            check(err < 1e-9, "Scalar and batch differ at native knee coordinates")
            a = ref.standing[-model.na :]
            for i, row in enumerate(audit_history(history, model)):
                v = command[i]
                yield number(
                    {
                        "step": step,
                        "slot": slot,
                        "draw": block * BATCH + i,
                        "mean_excitation": float(v.mean()),
                        "edge": float(np.mean((v == 0) | (v == 1))),
                        "rms_to_screen": float(np.sqrt(np.mean((v - a) ** 2))),
                        "first_score": float(ep.batch.reward[0, i]),
                        "scalar_knee_delta_deg": err if i == 0 else None,
                        **row,
                    }
                )
    finally:
        world.close()


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("steps", nargs="+", type=int)
    p.add_argument("--wait", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads((a.run / "config.json").read_text())
    opt = argparse.Namespace(**cfg["options"])
    check(
        all(digest(Path(k)) == v for k, v in INPUTS.items())
        and opt.expert == "kinesis"
        and opt.reset_activation == "zero"
        and opt.control_ms == 40
        and opt.seed == 7,
        "Wrong conditions",
    )
    opt.candidates = 1
    opt.threads = 1
    lib = Library(Path(REFERENCES), Path("runs/experiments/65/donor/knee.npz"), opt)
    a.out.mkdir(exist_ok=False)
    for step in a.steps:
        net, stamp = frozen(a.run, step, cfg, a.wait)
        if net is None:
            net = lib.fresh(opt).eval()
        start = perf_counter()
        data = [
            r
            for m, ref in zip(lib.models, lib.clips, strict=True)
            for r in noisy(net, m, ref, step)
        ]
        check(len(data) == 10 * BATCH * BLOCKS, "Missing resets")
        f = f"draws-{step}.csv"
        save(a.out, f, data)
        counts = {
            k: sum(r[k] for r in data)
            for k in ("strict40", "strict80", "recovery40", "first_micro")
        }
        meta = {
            "step": step,
            "stamp": stamp,
            "table": digest(a.out / f),
            "elapsed_s": perf_counter() - start,
            "count": len(data),
            "native_substeps": len(data) * 40,
            "direct_substeps": len(data) * 20 // BATCH,
            **counts,
        }
        (a.out / f"draws-{step}.json").write_text(json.dumps(meta, indent=2))
        print(meta, flush=True)
        del net


if __name__ == "__main__":
    run()
