"""Separate activation integration error from force and contact dynamics."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_session import Session
from native_report import save
from scipy.integrate import solve_ivp


def reference(drive, x, u):
    laws = [a.getActivationModel() for a, _ in drive.parts]

    def derivative(_, v):
        base = [
            mj.mju_muscleDynamics(c, a, p)
            for c, a, p in zip(u[:416], v[:416], drive.base.params, strict=True)
        ]
        shoulder = [
            law.calcDerivative(float(a), float(c))
            for law, a, c in zip(laws, v[416:], u[416:], strict=True)
        ]
        return np.array(base + shoulder)

    sol = solve_ivp(derivative, (0, 0.01), x, method="DOP853", rtol=1e-11, atol=1e-13)
    if not sol.success:
        raise RuntimeError(sol.message)
    y = sol.y[:, -1].copy()
    y[416:] = [
        law.clampActivation(float(a)) for law, a in zip(laws, y[416:], strict=True)
    ]
    return y


def audit(folder, lib):
    commands = [np.ones(436), np.zeros(436), np.linspace(0.05, 0.95, 436)]
    oracle = []
    for method in ("euler", "rk4", "left_half", "split"):
        for ms in (1, 0.5, 0.25):
            s = Session(folder, lib, ms, 3, method=method)
            x = s.reset()["activation"]
            if not oracle:
                names = s.names
                oracle.append(x)
                for u in commands:
                    oracle.append(reference(s.live.drive, oracle[-1], u))
            np.testing.assert_array_equal(x, oracle[0])
            if s.names != names:
                raise ValueError("order")
            for i, u in enumerate(commands, 1):
                obs, invalid, end, info = s.step(u)
                if invalid or end != (i == 3):
                    raise ValueError("incomplete")
                err = abs(obs["activation"] - oracle[i])
                yield {
                    "method": method,
                    "ms": ms,
                    "window": i,
                    "base_max": err[:416].max(),
                    "shoulder_max": err[416:].max(),
                    "rms": np.sqrt(np.mean(err**2)),
                    "root_z_m": obs["qpos"][2],
                    "support_N": sum(r["avg_N"] for r in info["support"]),
                }


if __name__ == "__main__":
    save(Path(sys.argv[3]), "activation", list(audit(Path(sys.argv[1]), sys.argv[2])))
