"""No reference loader, no teacher and no optimization. Untrained CPU plumbing only."""

import io
import sys
from pathlib import Path

import numpy as np
import torch
from body_session import Session
from command_actor import Direct
from native_report import save


def inputs(obs, previous, request):
    if set(obs) != {"qpos", "qvel", "activation"}:
        raise ValueError("unexpected feedback")
    return (
        *[
            torch.tensor(obs[n], dtype=torch.float32)[None]
            for n in ("qpos", "qvel", "activation")
        ],
        previous,
        request,
    )


def replay(folder, lib, ms, *, extended=False):
    torch.set_num_threads(1)
    torch.manual_seed(59)
    session = Session(
        folder,
        lib,
        ms,
        5,
        squat=True,
        include_levator=extended,
        fiber_start="static" if extended else "legacy",
    )
    start = session.reset()
    actor = Direct(session.names)
    request = torch.tensor([[1.0, 0.0, 0.0]])
    previous = torch.zeros(1, len(session.names))
    out = actor(*inputs(start, previous, request))
    loss = out.square().mean()
    loss.backward()
    norm = torch.nn.utils.get_total_norm([p.grad for p in actor.parameters()])
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("gradient")
    saved = io.BytesIO()
    torch.save(actor.state_dict(), saved)
    histories = []
    with torch.no_grad():
        for trial in range(2):
            if trial:
                start = session.reset()
                saved.seek(0)
                actor = Direct(session.names)
                actor.load_state_dict(torch.load(saved, weights_only=True), strict=True)
            previous = torch.zeros(1, len(session.names))
            obs = start
            for i in range(5):
                u = actor(*inputs(obs, previous, request))
                obs, stop, end, info = session.step(u[0].numpy())
                if stop or end != (i == 4):
                    raise RuntimeError("guard")
                previous = u
                state = np.concatenate([*obs.values(), u[0].numpy()])
                if trial == 0:
                    histories.append(state)
                else:
                    np.testing.assert_array_equal(histories[i], state)
                    yield {
                        "ms": ms,
                        "tick": i + 1,
                        "rows": u.numel(),
                        "u_min": float(u.min()),
                        "u_max": float(u.max()),
                        "initial_grad_norm": float(norm),
                        "state_diff": max(abs(histories[i] - state)),
                        "min_foot_N": min(r["min_N"] for r in info["support"]),
                        "max_slip_mm": max(r["max_move_mm"] for r in info["support"]),
                        "label": "untrained",
                    }


if __name__ == "__main__":
    save(
        Path(sys.argv[3]),
        "direct",
        [
            r
            for ms in (1, 0.5, 0.25)
            for r in replay(
                Path(sys.argv[1]),
                sys.argv[2],
                ms,
                extended="--extended" in sys.argv[4:],
            )
        ],
    )
