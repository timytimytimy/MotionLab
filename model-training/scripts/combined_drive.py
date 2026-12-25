"""One named 436/438-column command stream for CPU shoulder diagnostics."""

import numpy as np
from excitation import Excitation, integrate_activation


class Combined:
    def __init__(self, joint, names, commands, period_s):
        self.joint = joint
        self.names = tuple(names)
        self.u = np.array(commands, dtype=float, copy=True)
        if (
            len(self.names) not in (436, 438)
            or len(set(self.names)) != len(self.names)
            or any(type(n) is not str or not n for n in self.names)
        ):
            raise ValueError("names")
        if (
            self.u.ndim != 2
            or self.u.shape[1] != len(self.names)
            or not np.all((0 <= self.u) & (self.u <= 1))
        ):
            raise ValueError("command")
        self.u.flags.writeable = False
        self.period_s = period_s

    def bind(self, m, ids, names, initial, h, ticks):
        keys = list(self.joint.forces)
        if len(keys) != len(self.names) - 416 or set(self.names) != set(names) | set(
            keys
        ):
            raise ValueError("inventory")
        self.base = Excitation(
            names, self.u[:, [self.names.index(n) for n in names]], self.period_s
        )
        self.base.bind(m, ids, names, initial, h, ticks)
        self.base_indices = [self.names.index(n) for n in names]
        self.indices = [self.names.index(n) for n in keys]
        self.parts = [None] * len(keys)
        for ix, bank in self.joint.banks:
            for i, (_, a, _) in zip(ix, bank.parts, strict=True):
                if (
                    self.parts[i] is not None
                    or a.getName() != keys[i][6:-2]
                    or a.getIgnoreActivationDynamics(bank.state)
                ):
                    raise ValueError("bank order")
                self.parts[i] = (a, bank.state)
        if None in self.parts:
            raise ValueError("missing shoulder")
        observed = np.array([a.getActivation(s) for a, s in self.parts])
        np.testing.assert_array_equal(observed, self.joint.codes)
        self.history = [np.r_[initial, observed]]

    def advance(self, k, activation, *, command=None, method="euler"):
        current = self.history[-1][416:]
        row = self.u[k // self.base.repeat] if command is None else np.asarray(command)
        if row.shape != (len(self.names),) or not np.all((0 <= row) & (row <= 1)):
            raise ValueError("command")
        cmd = row[self.indices]
        new = self.base.advance(
            k,
            activation,
            method=method,
            command=None if command is None else row[self.base_indices],
        )
        values = []
        for (a, s), v, u in zip(self.parts, current, cmd, strict=True):
            if a.getActivation(s) != v:
                raise ValueError("unexpected external change")
            law = a.getActivationModel()
            x = integrate_activation(
                v,
                self.base.h,
                lambda x, law=law, u=u: law.calcDerivative(float(x), float(u)),
                method,
            )
            if not np.isfinite(x) or x > 1 or x < 0:
                raise ValueError("activation step")
            # Millard's model has a nonzero minimum activation even for zero excitation.
            values.append(law.clampActivation(x))
        for (a, s), v in zip(self.parts, values, strict=True):
            a.setActivation(s, v)
        self.history.append(np.r_[new, values])
        return new
