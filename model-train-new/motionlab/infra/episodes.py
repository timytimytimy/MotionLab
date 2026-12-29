"""Fixed-budget on-device episodes. The caller supplies a policy and terminal semantics."""

import torch


@torch.no_grad()
def batch_rollout(env, initial, act, block, period):
    if block < 1 or period <= 0 or len(initial) != env.lanes:
        raise ValueError("Invalid rollout dimensions")
    state = env.start(initial)
    ticks = []
    for t in range(0, period, block):
        control = act(state, t // block)
        for _ in range(min(block, period - t)):
            state, metric = env.step(control)
            ticks.append(metric)
        if not env.live:
            break
    out = torch.stack(ticks)
    if not torch.isfinite(out).all():
        raise FloatingPointError("Nonfinite signal in physical rollout")
    if len(ticks) < period:
        out = torch.nn.functional.pad(out, (0, 0, 0, 0, 0, period - len(ticks)))
    return out, dict(
        active_ticks=env.terminal_inclusive_ticks, computed_ticks=env.physical_ticks
    )


def mask_prefix(lengths, period, block):
    """Count the failure tick once. The task's finite horizon ends at period."""
    if lengths.ndim != 1 or min(period, block) < 1:
        raise ValueError("Bad lengths")
    start = torch.arange(0, period, block, device=lengths.device)[:, None]
    stop = (lengths + 1).clamp(max=period)
    n = (stop - start).clamp(0, block)
    final = (n > 0) & ((start + n) == stop)
    return n.to(torch.float32) / block, final
