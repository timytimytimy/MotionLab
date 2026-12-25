"""One uninterrupted, unloaded CPU episode. No export of private transition data."""

import numpy as np
from body_checkpoint import identity


def capture(session):
    live = session.live
    k, d, fiber = live.boundary
    if (
        session.clock.steps != k
        or k % live.repeat
        or session.clock.pending
        or session.clock.reason
    ):
        raise ValueError("interrupted")
    shoulder = []
    for a, s in live.drive.parts:
        if a.getIgnoreTendonCompliance(s):
            shoulder.append(0.0)
        else:
            shoulder.append(a.getFiberLength(s))
    values = np.r_[fiber, shoulder]
    if not np.isfinite(values).all() or (values[:416] <= 0).any():
        raise ValueError("fiber")
    return np.concatenate([d.qpos, d.qvel, live.drive.history[-1], values])


class Trace:
    def __init__(self, session):
        if not session.squat or session.run is None or session.clock.steps:
            raise ValueError("requires reset")
        if len(session.names) != 436:
            raise ValueError("WM pilot requires the 436-channel bank")
        self.session = session
        self.live = session.live
        self.model = identity(self.live.boundary[1].model, self.live)
        self.states = [capture(session)]
        self.compliant = np.array(
            [not a.getIgnoreTendonCompliance(s) for a, s in self.live.drive.parts]
        )
        self.actions = []
        self.impulses = []
        self.sealed = False
        self.invalid = False

    def step(self, action):
        if self.sealed or self.invalid:
            raise RuntimeError("episode finished")
        s = self.session
        self.invalid = True
        if s.live is not self.live:
            raise RuntimeError("reset during trace")
        u = np.array(action, float, copy=True)
        obs, stop, end, info = s.step(u)
        if stop:
            raise ValueError("invalid physics")
        state = capture(s)
        np.testing.assert_array_equal(
            state[:707], np.r_[obs["qpos"], obs["qvel"], obs["activation"]]
        )
        if info["substep"] != (len(self.actions) + 1) * self.live.repeat:
            raise ValueError("nonconsecutive")
        rows = {r["side"]: r for r in info["support"]}
        impulse = np.array([rows[key]["impulse_Ns"] for key in "lr"])
        if not np.isfinite(impulse).all():
            raise ValueError("contact")
        self.states.append(state)
        self.actions.append(u)
        self.impulses.append(impulse)
        self.sealed = end
        self.invalid = False
        return obs

    def windows(self, k):
        if (
            self.invalid
            or not self.sealed
            or type(k) is not int
            or not 1 <= k <= len(self.actions)
        ):
            raise ValueError("unsealed or too short")
        for i in range(len(self.actions) - k + 1):
            yield (
                np.stack(self.states[i : i + k + 1]),
                np.stack(self.actions[i : i + k]),
                np.stack(self.impulses[i : i + k]),
            )
