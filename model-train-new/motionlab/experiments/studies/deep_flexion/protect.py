"""Choose a supervised update by full physical episodes on training subjects only.

Reject a change that loses any solved training case. An improvement in the
short-horizon fit is never sufficient. Rank ties in favor of the smaller step.
"""

from pathlib import Path
import argparse
import time
import torch
from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir, MIB
from .evaluation import load
from .panels import collect, bench, summarize
from .population import Population
from .fresh import save, policy_record


@torch.no_grad()
def direction(model, trial):
    allowed = {"net.body.response", "net.response_map"}
    original = model.state_dict()
    changed = trial.state_dict()
    if set(original) != set(changed) or any(
        not torch.equal(t, changed[k]) for k, t in original.items() if k not in allowed
    ):
        raise ValueError(
            "Expected a feedback update with unchanged basis, gate and encoder"
        )
    n = model.body.axes.shape[1]
    if not torch.equal(model.net.response_map[:, :n], trial.net.response_map[:, :n]):
        raise ValueError("Bases must be fixed")
    return [(original[k], original[k].clone(), changed[k]) for k in sorted(allowed)]


def accepted(old, rows):
    def victories(records):
        return {(r["case"], r["angle"]) for r in records if r["atg_contact"]}

    orig = victories(old)
    new = victories(rows)
    return len(new - orig), len(orig - new)


@torch.no_grad()
def main(a, run):
    torch.set_num_threads(1)
    started = time.perf_counter()
    actor, cfg, _ = load(a.base, a.archive)
    trial, new, _ = load(a.target, a.archive)
    if new["corrections"]["behavior"] != sha(a.base):
        raise ValueError("Different behavior model")
    pop = Population(a.archive, a.web, a.cache)
    batch = collect(pop, cfg, ["train", "rollin"], [25.0])
    actor.to(a.device)
    trial.to(a.device)
    change = direction(actor, trial)
    report = dict(
        base=sha(a.base),
        trial=sha(a.target),
        scores=[],
        setup_s=time.perf_counter() - started,
    )
    selection = 0.0
    max_gain = 0
    for i, f in enumerate([0.0, *sorted(a.steps)]):
        if f < 0 or f > 1:
            raise ValueError("Non-interpolating step")
        for p, start, end in change:
            p.copy_(torch.lerp(start, end, f))
        rows, timing = bench(
            actor,
            cfg,
            batch,
            name="fraction-" + str(i),
            device=a.device,
            workers=a.threads,
            chunk=72,
        )
        if not i:
            base = rows
        gained, lost = accepted(base, rows)
        if lost == 0 and gained > max_gain:
            selection, max_gain = f, gained
        stats = dict(
            scale=f, gained=gained, lost=lost, summary=summarize(rows), timing=timing
        )
        report["scores"].append(stats)
        print(
            "scale",
            f,
            "gained",
            gained,
            "lost",
            lost,
            "hits",
            [(r["split"], r["hits"]) for r in stats["summary"]],
            "s",
            round(timing["seconds"], 2),
            flush=True,
        )
        run.csv("fraction-" + str(i) + ".csv", rows)
        run.json("results.json", report, replace=True)
    if selection:
        for p, start, end in change:
            p.copy_(torch.lerp(start, end, selection))
        meta = dict(
            new,
            train_backtrack=dict(
                scale=selection, gained=max_gain, source=report["trial"]
            ),
        )
        report["policy"] = save(run, "policy.pt", policy_record(actor, meta))
    else:
        report["policy"] = report["base"]
    report.update(
        selected=selection, gained=max_gain, seconds=time.perf_counter() - started
    )
    run.json("results.json", report, replace=True)
    print("selected", selection, max_gain, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("web", "archive", "base", "target", "cache", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--steps",
        type=float,
        nargs="+",
        default=[0.015625, 0.03125, 0.0625, 0.125, 0.25, 0.5],
    )
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    with workdir(a.out, peak=256 * MIB) as run:
        main(a, run)
