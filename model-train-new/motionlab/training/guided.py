"""Local policy improvement with actual muscle-only branches and kinematic costs."""

import hashlib
import time

import numpy as np

from motionlab.body.physics import mj
from motionlab.data.search import Search
from motionlab.data.student_data import ledger
from motionlab.evaluation.metrics import result
from motionlab.evaluation.validation import evaluate
from motionlab.tasks.squat_progress import BLOCK, GOAL, PERIOD


def kinematic_targets(m, x, path, case):
    """Read ONLY poses and velocities into the training score. No old actions."""
    expected = next(
        item["states"] for item in ledger()["conditions"] if item["case"] == case
    )
    with np.load(path, allow_pickle=False) as source:
        raw = source["states"]
        if hashlib.sha256(raw.tobytes()).hexdigest() != expected:
            raise ValueError("Unverified training recording")
        qv = raw[:, : m.nq + m.nv].copy()
    if qv.shape != (PERIOD + 1, m.nq + m.nv) or not np.array_equal(
        qv[0], x[: qv.shape[1]]
    ):
        raise ValueError("Different starting body, stance, or movement duration")
    q, v = qv[:, : m.nq], qv[:, m.nq :]
    scratch = mj.MjData(m)
    centre = []
    speed = []
    for a, b in zip(q, v, strict=True):
        scratch.qpos[:] = a
        scratch.qvel[:] = b
        mj.mj_kinematics(m, scratch)
        mj.mj_comPos(m, scratch)
        mj.mj_comVel(m, scratch)
        mj.mj_subtreeVel(m, scratch)
        centre.append(scratch.subtree_com[1].copy())
        speed.append(scratch.subtree_linvel[1].copy())
    return (q, v, np.asarray(centre), np.asarray(speed)), expected


def improve(
    m, x, target, proposal, *, threads, iterations, windows, report, carry=False, goal=GOAL, prefix=None, continuous_limits=False
):
    """Fit finite-horizon state-value improvements to independent simulated branches.

    Proposals never contain archived muscle commands. The local solution is
    training data only. A policy must independently pass without this planner.
    """
    if not np.isfinite(goal) or goal <= 0:
        raise ValueError("Expected a positive physical goal")
    if len(proposal) < (PERIOD + BLOCK - 1) // BLOCK + windows or proposal.shape[
        1:
    ] != (m.nu,):
        raise ValueError("Expected one proposal per decision including lookahead")
    if (
        iterations < 1
        or windows < 1
        or not np.isfinite(proposal).all()
        or np.any((proposal < 0) | (proposal > 1))
    ):
        raise ValueError("Invalid exploration or physical muscle proposal")
    if prefix is None:
        prefix=np.empty((0,m.nu))
    if (prefix.shape!=(len(prefix),m.nu) or len(prefix)%BLOCK or len(prefix)>=PERIOD
            or not np.isfinite(prefix).all() or np.any((prefix<0)|(prefix>1))
            or not np.array_equal(np.repeat(prefix[::BLOCK],BLOCK,axis=0),prefix)):
        raise ValueError("A prefix must contain complete, valid muscle decisions")
    start = time.perf_counter()
    solver = Search(
        m,
        x,
        target,
        BLOCK,
        windows,
        threads,
        balance=True,
        bounded=True,
        spatial=True,
        ceiling=goal + 4,
        band_scale=True,
        geometry=True,
        upper=True,
        return_at=PERIOD - 61,
        continuous_limits=continuous_limits,
    )
    actions = []
    sequence = proposal[len(prefix)//BLOCK:len(prefix)//BLOCK+windows].copy()
    try:
        # Continue a search from its own previous muscle-only prefix.
        # Integrate every step from reset. No saved physics state is restored.
        for u in prefix:
            actions.append(u.copy())
            solver.execute(u)
        for t in range(len(prefix), PERIOD, BLOCK):
            for _ in range(iterations):
                sequence, alpha, cost = solver.optimize(sequence, t)
            for _ in range(min(BLOCK, PERIOD - t)):
                actions.append(sequence[0].copy())
                y = solver.execute(actions[-1])
            report(
                dict(
                    tick=len(actions),
                    steps=5 * solver.steps,
                    loss=cost,
                    scale=alpha,
                    depth_mm=y[2],
                    target_mm=1000 * (target[2][0, 2] - target[2][len(actions), 2]),
                    margin_deg=y[4],
                    support_N=y[5],
                    drift_mm=max(abs(y[:2])),
                    slip_mm=y[3],
                    elapsed_s=time.perf_counter() - start,
                )
            )
            if (
                y[4] < 0
                or y[5] <= 0
                or y[3] >= 30
                or abs(y[:2]).max() >= 30
                or y[2] > goal + 5
                or (continuous_limits and solver.d.body("head").xpos[2] < .70)
            ):
                break
            tail = sequence[-1] if carry else proposal[t // BLOCK + windows]
            sequence = np.concatenate((sequence[1:], tail[None]))
    finally:
        solver.close()
    trajectory = evaluate(
        dict(initial=x, period=PERIOD),
        lambda d, s, i: actions[i],
        1,
        m,
        max_steps=len(actions),
    )
    return trajectory, result(m, trajectory, goal), solver.steps * 5
