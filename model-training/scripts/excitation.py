"""Piecewise constant excitation in named muscle order for native body probes."""

import mujoco as mj
import numpy as np


def integrate_activation(x, h, rate, method):
    k1 = rate(x)
    if method == "euler":
        return x + h * k1
    if method != "rk4":
        raise ValueError("integrator")
    k2 = rate(x + h * k1 / 2)
    k3 = rate(x + h * k2 / 2)
    k4 = rate(x + h * k3)
    return x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6


class Excitation:
    def __init__(self, names, commands, period_s):
        self.names = tuple(names)
        self.commands = np.array(commands, dtype=float, copy=True)
        self.period_s = period_s
        if (
            len(set(self.names)) != 416
            or len(self.names) != 416
            or any(type(n) is not str or not n for n in self.names)
        ):
            raise ValueError("unique muscle names")
        if (
            self.commands.ndim != 2
            or self.commands.shape[1] != 416
            or not np.all((0 <= self.commands) & (self.commands <= 1))
        ):
            raise ValueError("excitation must be bounded")
        if not np.isfinite(period_s) or period_s <= 0:
            raise ValueError("period")
        self.commands.flags.writeable = False

    def bind(self, m, ids, names, initial, h, ticks):
        if np.shape(initial) != (416,) or not np.all((initial >= 0) & (initial <= 1)):
            raise ValueError("initial activation")
        if not np.isfinite(h) or h <= 0:
            raise ValueError("step")
        names = tuple(names)
        if (
            len(names) != 416
            or set(names) != set(self.names)
            or tuple(m.actuator(i).name for i in ids) != names
        ):
            raise ValueError("muscle order")
        if np.any(m.actuator_dyntype[list(ids)] != mj.mjtDyn.mjDYN_MUSCLE):
            raise ValueError("activation model")
        self.repeat = round(self.period_s / h)
        if (
            self.repeat <= 0
            or abs(self.repeat * h - self.period_s) > 1e-12
            or ticks <= 0
            or self.repeat * len(self.commands) != ticks
        ):
            raise ValueError("command clock")
        self.params = m.actuator_dynprm[list(ids), :3].copy()
        self.indices = [self.names.index(n) for n in names]
        self.h = h
        self.tick = 0
        self.history = [initial.copy()]

    def advance(self, k, activation, *, command=None, method="euler"):
        if (
            k != self.tick
            or k >= len(self.commands) * self.repeat
            or not np.array_equal(activation, self.history[-1])
        ):
            raise ValueError("state or clock")
        row = (
            self.commands[k // self.repeat] if command is None else np.asarray(command)
        )
        if row.shape != (416,) or not np.all((0 <= row) & (row <= 1)):
            raise ValueError("command")
        cmd = row[self.indices]

        def rate(values):
            if (
                getattr(self, "vectorized", False)
                and not self.params[:, 2].any()
                and (self.params[:, :2] > 0).all()
            ):
                scale = 0.5 + 1.5 * values
                delta = cmd - values
                tau = np.where(
                    delta > 0, self.params[:, 0] * scale, self.params[:, 1] / scale
                )
                return delta / tau
            return np.array(
                [
                    mj.mju_muscleDynamics(u, a, p)
                    for u, a, p in zip(cmd, values, self.params)
                ]
            )

        new = integrate_activation(activation, self.h, rate, method)
        if not np.all((0 <= new) & (new <= 1)):
            raise ValueError("activation outside unit interval")
        self.tick += 1
        self.history.append(new.copy())
        return new
