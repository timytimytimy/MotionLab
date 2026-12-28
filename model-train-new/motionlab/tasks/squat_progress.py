"""Score only new movement at its attained depth, without a reference clock."""

import hashlib

import numpy as np

from motionlab.data.student_data import ledger
from motionlab.tasks.squat import strict_terminal

PERIOD = 461
GOAL = 400.0
HOLD = 50
BLOCK = 4


def _features(m):
    names = [
        f"{joint}_{side}"
        for side in ("r", "l")
        for joint in (
            "hip_flexion",
            "knee_angle",
            "ankle_angle",
            "hip_adduction",
            "hip_rotation",
        )
    ]
    joints = [
        m.joint(name)
        for name in names + ["flex_extension", "lat_bending", "axial_rotation"]
    ]
    return (
        np.array([joint.qposadr[0] for joint in joints]),
        m.nq + np.array([joint.dofadr[0] for joint in joints]),
    )


class MotionScore:
    """Build each branch from the training recording's states, never its commands."""

    def __init__(self, m, path, case, initial):
        rows = {i["case"]: i for i in ledger()["conditions"]}
        if case not in rows or not rows[case].get("states"):
            raise ValueError("Need an independently indexed training trajectory")
        self.q, self.v = _features(m)
        self.weight = m.body_mass.sum() * abs(m.opt.gravity[2])
        with np.load(path, allow_pickle=False) as log:
            state = log["states"]
            self.source = hashlib.sha256(state.tobytes()).hexdigest()
            if self.source != rows[case]["states"] or not np.array_equal(
                state[0], initial
            ):
                raise ValueError("Inconsistent body or training reference")
            h = log["metrics"]
            contact = log["loads"]
            self.hashes = dict(
                states=self.source,
                metrics=hashlib.sha256(h.tobytes()).hexdigest(),
                loads=hashlib.sha256(contact.tobytes()).hexdigest(),
            )
            if (
                contact.shape != (PERIOD, 5, 3)
                or len(h) != PERIOD
                or not np.isfinite(contact).all()
                or not np.isfinite(h).all()
                or (contact[:, :, :2] <= 0).any()
                or (contact[:, :, 2] >= 1).any()
            ):
                raise ValueError("Invalid support or motion measurements")
            loads = contact[:, :, :2].mean(1)
        z = h[:, 2]
        if len(z) != PERIOD or not 400 <= z.max() <= 405:
            raise ValueError("Wrong task")
        speed = np.diff(z, prepend=0) * 100
        fields = self.features(state[1:], speed, h[:, 3], loads)
        if not np.isfinite(fields).all():
            raise ValueError("Non-finite reference")
        peak = int(z.argmax())
        self.tables = []
        for seg in [slice(0, peak + 1), slice(None, peak - 1, -1)]:
            depths, idx = np.unique(z[seg], return_index=True)
            target = fields[seg][idx]
            grid = np.arange(0, 405.01, 0.25)
            self.tables.append(
                np.column_stack([np.interp(grid, depths, col) for col in target.T])
            )

    def features(self, state, speed, foot, force):
        return np.column_stack(
            (
                state[:, self.q] / np.deg2rad(15),
                state[:, self.v] / np.deg2rad(60),
                speed / 150,
                foot / 15,
                force / (0.25 * self.weight),
                state[:, 3:7],
            )
        )

    def quality(self, state, z, speed, foot, force):
        a = self.features(state, speed, foot, force)
        idx = np.rint(np.clip(z, 0, 405) * 4).astype(int)
        # Average the two directions at the same depth close to a turning point.
        w = np.clip(0.5 + speed / 20, 0, 1)[:, None]
        b = w * self.tables[0][idx] + (1 - w) * self.tables[1][idx]
        err = (a[:, :30] - b[:, :30]) ** 2
        angle = 2 * np.arccos(np.clip(abs((a[:, 30:] * b[:, 30:]).sum(-1)), 0, 1))
        groups = np.column_stack(
            (
                err[:, :10].mean(1),
                (err[:, 10:13].sum(1) + (angle / np.deg2rad(15)) ** 2) / 4,
                err[:, 13:26].mean(1),
                err[:, 26],
                err[:, 27],
                err[:, 28:30].mean(1),
            )
        )
        return np.exp(-0.5 * groups).mean(1)


class Progress:
    """One 10 ms physical record per tick. Keep 2 ms strict support/limit gates."""

    def __init__(self, n, reference=None):
        self.reference = reference
        self.ticks = np.zeros(n, dtype=int)
        self.k0 = np.zeros((n, 2))
        self.z = np.zeros(n)
        self.peak = np.zeros(n)
        self.at = np.zeros(n, dtype=int)
        self.bottom = np.zeros(n, dtype=bool)
        self.rise = np.zeros(n)
        self.brake = np.zeros(n)
        self.hold = np.zeros(n, dtype=int)
        self.finished = np.zeros(n, dtype=bool)
        self.hits = np.zeros(n, dtype=bool)
        self.scores = np.zeros((n, 6))

    def reset(self, ids):
        for name, arr in vars(self).items():
            if isinstance(arr, np.ndarray):
                arr[ids] = 0

    def tick(self, active, state, measures, force):
        m = measures.numpy()
        failed = strict_terminal(measures).numpy() & active
        live = active & ~failed
        if not np.isfinite(m[active]).all() or not np.isfinite(state[active]).all():
            raise FloatingPointError("Non-finite physics")
        self.ticks += active
        first = live & (self.ticks == 1)
        self.k0[first] = m[first, 4:6]
        z = m[:, 2]
        speed = (z - self.z) * 100
        self.z[live] = z[live]
        better = live & (z > self.peak)
        old = np.clip(self.peak / GOAL, 0, 1)
        self.peak[better] = z[better]
        self.at[better] = self.ticks[better]
        self.bottom[better] = (m[better, 6:8] < 0).all(1) & (
            (m[better, 4:6] - self.k0[better]) > 15
        ).all(1)
        d = np.clip(self.peak / GOAL, 0, 1)
        x = np.clip(z / GOAL, 0, 1)
        eligible = live & (self.peak <= 405)
        q = np.ones(len(m))
        if self.reference is not None and eligible.any():
            q[eligible] = self.reference.quality(
                state[eligible],
                z[eligible],
                speed[eligible],
                m[eligible, 3],
                force[eligible],
            )
        b = x * x * np.exp(-((speed / 100) ** 2)) * q
        db = np.where(eligible, np.maximum(b - self.brake, 0), 0)
        dr = np.where(eligible, np.maximum(d - x - self.rise, 0), 0)
        self.brake += db
        self.rise += dr
        stable = (
            live
            & (abs(z) <= 10)
            & (abs(speed) < 60)
            & (abs(m[:, 4:6] - self.k0) < 5).all(1)
        )
        self.hold[active] = np.where(stable, self.hold + 1, 0)[active]
        complete = live & (self.ticks == PERIOD)
        hit = (
            complete
            & (self.peak >= 400)
            & (self.peak <= 405)
            & self.bottom
            & (self.at <= PERIOD - HOLD)
            & (self.hold >= HOLD)
        )
        self.hits |= hit
        self.finished |= complete | failed
        terms = np.column_stack(
            (
                0.30 * (d - old) * eligible * (0.25 + 0.75 * q),
                0.15 * db,
                0.40 * dr * (0.25 + 0.75 * q),
                0.15 * self.rise**2 * np.minimum(self.hold / HOLD, 1) * complete,
                1.0 * hit,
                -0.5 * failed,
            )
        )
        self.scores += terms
        return terms.sum(1), speed
