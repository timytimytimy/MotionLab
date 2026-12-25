"""Paired native substep observation and integration-state restoration."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from body_cpu import fixture, mj
from w0_imagine import (
    BODIES,
    TERMS,
    MotionLib,
    MuscleGeometry,
    Native,
    SkeletonKinematics,
    StepCtx,
    TrackingHeads,
    restore,
)


@torch.no_grad()
def replay(weights, files):
    torch.set_num_threads(1)
    _, pi, _, _ = restore(Path(weights))
    m = fixture(False).compile()
    m.opt.iterations = 100
    m.opt.ls_iterations = 50
    kin = SkeletonKinematics(BODIES, "cpu", m)
    motion = MotionLib(files, kin, 0.01, "cpu")
    heads = TrackingHeads(kin, motion, MuscleGeometry(m, "cpu"))
    if motion.clip_len.min() < 101:
        raise ValueError("short")
    f = motion.clip_start
    S = motion.ref_state(f)
    seed = S[:4] + (S[4].clamp(kin.q_lo, kin.q_hi), S[5])
    sim = Native(m, kin, seed)
    fast = Native(m, kin, seed)
    prev = torch.zeros(len(files), 354)
    state = sim.read()
    flag = mj.mjtState.mjSTATE_INTEGRATION

    def snapshot(d):
        x = np.empty(mj.mj_stateSize(m, flag))
        mj.mj_getState(m, d, x, flag)
        return x

    errors = []
    for step in range(100):
        ctx = StepCtx(state, f + step, prev)
        a = pi(torch.cat([getattr(heads, k)(ctx) for k in TERMS], -1), heads.goal(ctx))
        if step == 50:
            checkpoint = [snapshot(d) for d in sim.batch]
            saved_state = state
            saved_prev = prev
        state = sim.step(a, record=True)
        other = fast.step(a)
        for u, v in zip(state, other, strict=True):
            torch.testing.assert_close(u, v, atol=0, rtol=0)
        for d, d2, (_, mean, peak) in zip(
            sim.batch, fast.batch, sim.windows, strict=True
        ):
            np.testing.assert_array_equal(snapshot(d), snapshot(d2))
            errors.append(abs(mean[:, 2] - sim.forces(d)))
        prev = a
    for d, x in zip(fast.batch, checkpoint, strict=True):
        mj.mj_resetData(m, d)
        mj.mj_setState(m, d, x, flag)
    for step in range(50, 100):
        ctx = StepCtx(saved_state, f + step, saved_prev)
        saved_prev = pi(
            torch.cat([getattr(heads, k)(ctx) for k in TERMS], -1), heads.goal(ctx)
        )
        saved_state = fast.step(saved_prev, record=True)
    for d, d2 in zip(sim.batch, fast.batch, strict=True):
        np.testing.assert_array_equal(snapshot(d), snapshot(d2))
    return dict(
        clips=len(files),
        steps=100,
        restore_step=50,
        exact=True,
        endpoint_vs_average_max_N=float(np.max(errors)),
        mean_abs_N=float(np.mean(errors)),
    )


if __name__ == "__main__":
    print(json.dumps(replay(sys.argv[1], sys.argv[2:]), allow_nan=False))
