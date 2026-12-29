"""Trace original no-noise training stands through muscle activation and movement.

Diagnostics use each policy's own issued commands. All secondary forward calls
read snapshots. Do not splice them back into an episode or use them as labels.
"""

from argparse import ArgumentParser
from collections import Counter
from copy import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from motionlab.body.physics import arms, basis, independent, mj
from motionlab.experiments.workspace import MIB, workdir
from motionlab.tasks.tracking import Targets, observe
from motionlab.training.tracking_rollout import rollout
from .kinesis_probe import SEEDS, standing
from .probe import JOINTS, Meter, details
from .screen import BASE, describe, environment, load


def geometry(m):
    ids = independent(m)
    selected = [m.joint(name).id for name in JOINTS]
    if m.opt.integrator != mj.mjtIntegrator.mjINT_EULER or m.opt.timestep != 0.002:
        raise ValueError("Expected native 2 ms Euler body")
    if (
        m.nu != 354
        or m.na != 354
        or not np.array_equal(m.actuator_actadr, np.arange(m.nu))
    ):
        raise ValueError("Actuator and muscle-state channels differ")
    cols = [6 + list(ids).index(j) for j in selected]
    return ids, m.jnt_qposadr[selected], cols


def contributions(m, d, cols):
    """Signed generalized actuator moments projected onto independent motions.

    The virtual-displacement basis includes coupled coordinates. Actual muscle
    forces and geometry are read at the unsnapped physical pose.
    """
    B = basis(m, d)[:, cols]
    signed = arms(m, d, B)
    torques = -signed * d.actuator_force[:, None]
    if not np.allclose(torques.sum(0), B.T @ d.qfrc_actuator, atol=1e-8, rtol=1e-9):
        raise RuntimeError("Virtual-work cross-check failed")
    return signed, torques


def groups(moments):
    """Use initial effective moment arms, fixed names across this trace."""
    for j, side in enumerate("rl", start=2):
        for role, sign in (("flex", 1), ("extend", -1)):
            mask = sign * moments[:, j] > 1e-6
            if not mask.any():
                raise RuntimeError("Missing knee muscle direction")
            yield j, side, role, np.flatnonzero(mask)


def response(m, initial, commands, ticks, seed, slot):
    ids, qidx, cols = geometry(m)
    d = mj.MjData(m)
    mj.mj_setState(m, d, np.r_[0.0, initial], mj.mjtState.mjSTATE_FULLPHYSICS)
    mj.mj_forward(m, d)
    np.testing.assert_array_equal(np.r_[d.qpos, d.qvel, d.act], initial)
    base = dict(seed=seed, slot=slot)
    posture = d.qpos[qidx].copy()
    h0 = d.subtree_com[1, 2]
    trace, muscles = [], []
    lo, hi = m.jnt_range[ids].T
    found = False
    for t in range(5 * ticks + 1):
        if t:
            mj.mj_step(m, d)
            if t % 5 == 0:
                mj.mj_forward(m, d)
        d.ctrl[:] = commands[min(t // 20, len(commands) - 1)]
        if found:
            continue
        obs = copy(d)
        mj.mj_forward(m, obs)
        moment, tau = contributions(m, obs, cols)
        if t == 0:
            roles = list(groups(moment))
            initial_dot = obs.act_dot.copy()
        if t == 1:
            np.testing.assert_allclose(
                obs.act,
                initial[-m.na :] + m.opt.timestep * initial_dot,
                atol=1e-11,
                rtol=0,
            )
        q = obs.qpos[m.jnt_qposadr[ids]]
        clearance = np.rad2deg(np.minimum(q - lo, hi - q))
        found = bool(clearance.min() < 0)
        row = dict(
            **base,
            ms=t * 2,
            activation=obs.act.mean(),
            command=obs.ctrl.mean(),
            dot_per_s=obs.act_dot.mean(),
            dot_rms_per_s=np.sqrt(np.mean(obs.act_dot**2)),
            mismatch_rms=np.sqrt(np.mean((obs.act - obs.ctrl) ** 2)),
            rise_mm=(obs.subtree_com[1, 2] - h0) * 1000,
            clearance_deg=clearance.min(),
            first_crossing=found,
        )
        for j, name in enumerate(JOINTS):
            row[name + "_deg"] = np.rad2deg(obs.qpos[qidx[j]])
            row[name + "_delta_deg"] = np.rad2deg(obs.qpos[qidx[j]] - posture[j])
            row[name + "_Nm"] = tau[:, j].sum()
        for j, side, role, idx in roles:
            group = role + "_" + side
            row[group + "_count"] = len(idx)
            row[group + "_act"] = obs.act[idx].mean()
            row[group + "_ctrl"] = obs.ctrl[idx].mean()
            row[group + "_dot_per_s"] = obs.act_dot[idx].mean()
            row[group + "_Nm"] = tau[idx, j].sum()
            if t in (0, 5):
                for i in idx:
                    muscles.append(
                        dict(
                            **base,
                            ms=t * 2,
                            side=side,
                            role=role,
                            muscle=m.actuator(int(i)).name,
                            act=obs.act[i],
                            command=obs.ctrl[i],
                            dot_per_s=obs.act_dot[i],
                            arm_m=moment[i, j],
                            tension_N=-obs.actuator_force[i],
                            moment_Nm=tau[i, j],
                        )
                    )
        trace.append(row)
    return trace, muscles, np.r_[d.qpos, d.qvel, d.act]


def reset_check(policy, reader, plan, weight):
    """Assert exact state order and no previous command at a new episode."""
    actor = policy.actor
    x = reader.reset(plan.initial, plan.origin, plan.feet)
    torch.testing.assert_close(x, plan.initial, rtol=0, atol=0)
    for i, d in enumerate(reader.world.ds):
        assert not d.ctrl.any() and d.time == 0
        np.testing.assert_array_equal(
            np.r_[d.qpos, d.qvel, d.act], plan.initial[i].numpy()
        )
    body = reader.observe(first=True)
    if body.loads.any():
        raise RuntimeError("Loads leaked across reset")
    current = observe(body, plan.origin, plan.neutral, plan.at(0).peak)
    state = actor.select(x)
    torch.testing.assert_close(
        state[:, -354:], plan.initial[:, -354:].to(state), rtol=0, atol=0
    )
    ctx = actor.tracking(
        actor.context(plan.condition, actor.select(plan.standing)),
        plan.tokens(current, body, 0, weight),
        peak=plan.peak,
    )
    _, u, memory, _ = actor.advance(state, ctx)
    frame = memory.frames[-1]
    k = state.shape[-1]
    if memory.frames[:-1].any() or frame[:, k : k + 354].any() or frame[:, -1].any():
        raise RuntimeError("History leaked across reset")
    torch.testing.assert_close(frame[:, k - 354 : k], state[:, -354:], rtol=0, atol=0)
    torch.testing.assert_close(memory.issued, u, rtol=0, atol=0)
    return u


def result(rows):
    return dict(
        n=len(rows),
        pass40=sum(r["survived40"] for r in rows),
        pass80=sum(r["survived80"] for r in rows),
        pass160=sum(r["survived160"] for r in rows),
        ctrl=float(np.mean([r["mean_command"] for r in rows])),
        activation=float(np.mean([r["a0"] for r in rows])),
        first_limit_ms=np.percentile(
            [r["first_limit_ms"] for r in rows if r["first_limit_ms"]], [0, 50, 100]
        ).tolist()
        if any(r["first_limit_ms"] for r in rows)
        else [],
        first=Counter(r.get("simultaneous") or "other" for r in rows),
        substeps=sum(r["ticks"] for r in rows) * 5,
        max_replay_error=max(r["replay_error"] for r in rows),
        reward_range=np.ptp([r["first_reward"] for r in rows]).item(),
    )


@torch.no_grad()
def run(folder):
    start = perf_counter()
    with workdir(folder, peak=32 * MIB) as out:
        args, original = load(SEEDS[0])
        lib = standing(original)
        qualification = [r for r in lib.log if r["phase"] == "standing"]
        if len(qualification) != 18 or not all(r["passed"] for r in qualification):
            raise RuntimeError("Missing approved stands")
        out.json(
            "config.json",
            dict(
                describe(original, SEEDS[0]),
                network_seeds=SEEDS,
                explore=False,
                horizon=4,
                stage="standing",
                starts=len(lib.starts),
            ),
        )
        out.csv("qualification.csv", qualification)
        attempts, trajectories, muscles = [], [], []
        reader, weight = environment(lib, Meter)
        world = reader.world
        try:
            plan = Targets(world, lib.clips, lib.starts, 4)
            for seed in SEEDS:
                args.seed = seed
                policy = lib.fresh(args).eval()
                before = reset_check(policy, reader, plan, weight)
                episode = rollout(policy, reader, plan, weight)
                b = episode.batch
                torch.testing.assert_close(b.issued[0], before, atol=0, rtol=0)
                torch.testing.assert_close(b.issued, b.mean, atol=0, rtol=0)
                rows = list(details(lib, world, episode, "deterministic", seed))
                for i, r in enumerate(rows):
                    init = plan.initial[i].numpy()
                    trace, names, final = response(
                        world.models[i],
                        init,
                        b.issued[:, i].double().numpy(),
                        r["ticks"],
                        seed,
                        r["slot"],
                    )
                    delta = float(np.max(np.abs(final - world.x[i])))
                    if delta > 1e-10:
                        raise RuntimeError(
                            f"Shadow trace diverges from native production {delta}"
                        )
                    cross = trace[-1]["ms"] if trace[-1]["first_crossing"] else None
                    if cross != r.get("first_limit_ms"):
                        raise RuntimeError("Native first limit differs")
                    trajectories.extend(trace)
                    muscles.extend(names)
                    r.update(seed=seed, a0=init[-354:].mean(), replay_error=delta)
                after = reset_check(policy, reader, plan, weight)
                torch.testing.assert_close(after, before, atol=0, rtol=0)
                attempts.extend(rows)
                print(seed, json.dumps(result(rows)), flush=True)
            out.csv("attempts.csv", attempts)
            out.csv("substeps.csv", trajectories)
            out.csv("muscles.csv", muscles)
            summary = result(attempts)
            summary.update(
                seconds=perf_counter() - start, shadow_substeps=summary["substeps"]
            )
            out.json("summary.json", summary)
            print(json.dumps(summary), flush=True)
        finally:
            world.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="activation-audit")
    opt = parser.parse_args()
    if Path(opt.output).name != opt.output or not opt.output:
        parser.error("Expected an output directory name")
    run(BASE / opt.output)
