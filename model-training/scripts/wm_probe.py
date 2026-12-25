"""Finite difference, analytic and native comparisons without training."""

import sys
from pathlib import Path

import numpy as np
import torch
from body_session import Session
from native_report import save
from wm_activation import Activation
from wm_window import Trace


def trial(folder, lib, ms, method):
    s = Session(folder, lib, ms, 10, squat=True, method=method)
    u = s.reset()["activation"]
    layer = Activation(s.live)
    log = Trace(s)
    for i in range(10):
        a = u.copy()
        a[i::31] = 1.0
        a[(i + 15) :: 31] = 0.0
        log.step(a)
    rows = list(log.windows(8))
    states, actions, impulses = (
        torch.tensor(np.stack(a)) for a in zip(*rows, strict=True)
    )
    act = states[:, 0, 271:707]
    peak = 0.0
    for j in range(8):
        act = layer(act, actions[:, j])
        target = states[:, j + 1, 271:707]
        torch.testing.assert_close(act, target, atol=1e-12, rtol=0.0)
        peak = max(peak, float((act - target).abs().max()))
    # Stay away from floors and switching surfaces for the derivative check.
    x = torch.full((2, 436), 0.4, dtype=torch.double)
    u = (
        torch.tensor([0.2, 0.7], dtype=torch.double)[:, None]
        .repeat(1, 436)
        .requires_grad_()
    )
    grad = torch.autograd.grad(layer(x, u).sum(), u)[0]
    numeric = (layer(x, u.detach() + 1e-6) - layer(x, u.detach() - 1e-6)) / 2e-6
    torch.testing.assert_close(grad, numeric, atol=2e-9, rtol=0.0)
    return {
        "ms": ms,
        "method": method,
        "windows": len(rows),
        "state_dim": states.shape[-1],
        "shoulder_compliant": int(log.compliant.sum()),
        "min_impulse_Ns": float(impulses.min()),
        "fiber_change_mm": 1000
        * float((states[:, 1:, 707:] - states[:, :-1, 707:]).abs().max()),
        "activation_delta": peak,
        "max_gradient_error": float((grad - numeric).abs().max()),
        "status": "diagnostic_only",
    }


if __name__ == "__main__":
    folder, lib, out, ms, method = sys.argv[1:]
    save(
        Path(out),
        "activation_" + ms + "_" + method,
        [trial(Path(folder), lib, float(ms), method)],
    )
