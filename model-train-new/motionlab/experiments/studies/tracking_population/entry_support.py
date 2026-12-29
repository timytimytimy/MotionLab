"""Does a high immediate tracking score imply sustained physical support?"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from motionlab.body.physics import mj
from motionlab.experiments.tracking import Library
from motionlab.infra.storage import digest
from motionlab.tasks.squat import strict_terminal
from motionlab.tasks.tracking import observe
from motionlab.tasks.tracking_rules import TrackingRules, distances, imitation

from .collect import check, number, rows, save
from .entry import JointTrace, inputs
from .run import INPUTS, REFERENCES


def independent(m, initial, command, ids):
    """Reference call sequence, using the standard MuJoCo binding without the batch wrapper."""
    d = mj.MjData(m)
    mj.mj_resetData(m, d)
    mj.mj_setState(m, d, np.r_[0.0, initial], mj.mjtState.mjSTATE_FULLPHYSICS)
    mj.mj_forward(m, d)
    d.ctrl[:] = command
    q = []
    for i in range(20):
        mj.mj_step(m, d)
        q.append(d.qpos[m.jnt_qposadr[ids]].copy())
        if i % 5 == 4:
            mj.mj_forward(m, d)
    check(
        abs(d.time - 0.04) < 1e-10 and not any(w.number for w in d.warning),
        "Invalid direct replay",
    )
    return np.stack(q)


@torch.no_grad()
def probe(model, ref, zero, label, u):
    rules = TrackingRules(zero=zero, marker_stop=True, terminal_score=True)
    slot = ref.row["case"]["slot"]
    world = JointTrace(model, 1)
    try:
        reader, plan = inputs(world, ref, [ref.standing], 25)
        init = rules.initial(plan.initial, model.na)
        reader.reset(init, plan.origin, plan.feet)
        cmd = torch.from_numpy(u[None]).double()
        raw = independent(model, init[0].numpy(), u, world.idx)
        track = []
        t = 0
        first = None
        peak = 0.0
        last = 0.0
        delta = 0.0
        for k in range(plan.horizon):
            for _ in range(4):
                x, metric = world.step(cmd)
                if t < 4:
                    error = np.abs(
                        world.joint_trace[0].numpy() - raw[5 * t : 5 * t + 5]
                    ).max()
                    delta = max(delta, float(error))
                t += 1
                if strict_terminal(metric).item() and first is None:
                    first = t
                if rules.tick_failure(metric).item():
                    break
            if t % 4:
                break
            actual = observe(
                reader.observe(), plan.origin, plan.neutral, plan.at(k).peak
            )
            goal = plan.at(k + 1)
            value = imitation(actual, goal, x, cmd).item()
            distance = distances(actual, goal).item()
            track.append(value)
            last = float(metric[0, 2])
            peak = max(peak, last)
            if rules.tick_failure(metric).item() or distance > 0.15:
                break
        check(track and delta < 1e-11, "Direct and accelerated physics disagree")
        return number(
            {
                "slot": slot,
                "initial": "zero" if zero else "recruit",
                "probe": label,
                "first_score": track[0],
                "score80": sum(track[:2]) if len(track) >= 2 else None,
                "score400": sum(track[:10]) if len(track) >= 10 else None,
                "valid_ms": 10 * (first - 1 if first else t),
                "first_strict_stop_ms": first * 10 if first else None,
                "tracking_ms": 10 * t,
                "drop_at_last_complete_mm": last,
                "peak_drop_mm": peak,
                "max_q_delta_rad": delta,
            }
        )
    finally:
        world.close()


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    t = perf_counter()
    cfg = json.loads((a.run / "config.json").read_text())
    opt = argparse.Namespace(**cfg["options"])
    check(all(digest(Path(k)) == v for k, v in INPUTS.items()), "Different inputs")
    # Only standing is used. Do not screen irrelevant intermediate frames here.
    opt.candidates = 1
    opt.threads = 2
    lib = Library(Path(REFERENCES), Path("runs/experiments/65/donor/knee.npz"), opt)
    paired = rows(a.run / "entry20" / "held-20.csv")
    table = []
    for model, ref in zip(lib.models, lib.clips, strict=True):
        for zero in (True, False):
            for label, u in (
                ("off", np.zeros(model.nu)),
                ("screen", ref.standing[-model.na :]),
            ):
                row = probe(model, ref, zero, label, u)
                match = [
                    r
                    for r in paired
                    if r["slot"] == str(row["slot"])
                    and r["initial"] == row["initial"]
                    and r["probe"] == label
                ]
                check(
                    len(match) == 1
                    and abs(float(match[0]["first_score"]) - row["first_score"]) < 1e-6
                    and (match[0]["strict80"] == "True") == (row["valid_ms"] >= 80),
                    "Different 80 ms result",
                )
                table.append(row)
    check(len(table) == 40, "All ten starting postures required")
    a.out.mkdir(exist_ok=False)
    save(a.out, "support.csv", table)
    summary = {
        "elapsed_s": perf_counter() - t,
        "direct_substeps": 20 * len(table),
        "native_substeps": sum(r["tracking_ms"] // 2 for r in table),
        "table": digest(a.out / "support.csv"),
    }
    (a.out / "support.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    run()
