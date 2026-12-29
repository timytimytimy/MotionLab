"""Native, policy-independent qualification of proposed episode starts."""

from dataclasses import dataclass
import numpy as np
import torch
from motionlab.infra.native import NativeWorld
from motionlab.tasks.squat import strict_terminal
from motionlab.tasks.tracking import PHASES


@dataclass(frozen=True)
class Start:
    clip: int
    step: int
    phase: int
    state: np.ndarray


def candidates(refs, models, seed, per_phase):
    """A reproducible candidate per phase, then extra random times without replacement."""
    if per_phase < 1:
        raise ValueError("Need at least one proposed time per phase")
    for i, (clip, m) in enumerate(zip(refs, models, strict=True)):
        slot = clip.row["case"]["slot"]
        rng = np.random.default_rng([seed, slot, 990])
        for phase, (low, high) in enumerate(
            zip(clip.bounds[:-1], clip.bounds[1:], strict=True)
        ):
            middle = (low + high - 1) // 2
            other = np.arange(low, high)
            for t in [
                middle,
                *rng.permutation(other[other != middle])[: per_phase - 1],
            ]:
                yield Start(i, int(t), phase, clip.initial(m, t))


def first_limits(m, ids, margin_deg, elapsed_ms=0):
    """Report all independent joints crossing at the first 2 ms substep."""
    crossed = np.flatnonzero((margin_deg < 0).any(axis=1))
    if not len(crossed):
        return dict(
            first_limit_ms=None, simultaneous="", max_excess_deg=None, worst_joint=""
        )
    t = int(crossed[0])
    names = [m.joint(ids[j]).name for j in np.flatnonzero(margin_deg[t] < 0)]
    worst = int(margin_deg.min(axis=0).argmin())
    return dict(
        first_limit_ms=elapsed_ms + 2 * (t + 1),
        simultaneous="|".join(names),
        max_excess_deg=float(-margin_deg.min()),
        worst_joint=m.joint(ids[worst]).name,
    )


def qualify(refs, models, starts, threads):
    """Probe 20 native substeps with the activation held. Discard all evolved states.

    Holding activation is used only in this throw-away test of initial conditions.
    Neither those commands nor their results enter policy observations or actions.
    """
    starts = list(starts)
    unique = list({id(models[s.clip]): models[s.clip] for s in starts}.values())
    ids = {id(m): i for i, m in enumerate(unique)}
    m = unique[0]
    subjects = unique, [ids[id(models[s.clip])] for s in starts]
    world = NativeWorld(m, len(starts), threads, subjects=subjects, trace_limits=True)
    values = torch.from_numpy(np.stack([s.state for s in starts]))
    try:
        world.start(values)
        world.c0[:] = [refs[s.clip].com[0] for s in starts]
        world.f0[:] = [refs[s.clip].feet for s in starts]
        score = []
        joints = []
        for _ in range(4):
            score.append(world.step(values[:, -m.na :])[1])
            joints.append(world.joint_trace.clone().numpy())
        trace = torch.stack(score)
        failures = strict_terminal(trace)
        q = np.concatenate(joints, axis=1)
        log = []
        approved = []
        for i, s in enumerate(starts):
            model = models[s.clip]
            lo, hi = model.jnt_range[world.idx].T
            clearance = np.rad2deg(np.minimum(q[i] - lo, hi - q[i]))
            detail = first_limits(model, world.idx, clearance)
            valid = not bool(failures[:, i].any())
            if valid:
                approved.append(s)
            log.append(
                dict(
                    slot=refs[s.clip].row["case"]["slot"],
                    phase=PHASES[s.phase],
                    step=s.step,
                    start_ms=40 * s.step,
                    passed=valid,
                    margin_deg=float(clearance.min()),
                    **detail,
                    min_load_N=float(trace[:, i, 10].min()),
                    max_drift_mm=float(trace[:, i, :2].abs().max()),
                )
            )
        return approved, log
    finally:
        world.close()
