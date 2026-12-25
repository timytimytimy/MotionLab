"""Independent event oracle for synchronized physical intervals. SI units."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Spec:
    calibration: str
    hz: int
    depth_m: float
    exit_m: float
    dwell_s: float
    extension_rad: float
    torso_rad_s: float
    slip_m: float
    bar_m_s: float | None  # None only for tasks without an independent bar

    def __post_init__(self):
        if (
            not self.calibration.strip()
            or type(self.hz) is not int
            or self.hz < 2
            or self.hz % 2
        ):
            raise ValueError("calibration id and exact half-second clock required")
        limits = [self.dwell_s, self.extension_rad, self.torso_rad_s, self.slip_m]
        if self.bar_m_s is not None:
            limits.append(self.bar_m_s)
        if (
            not all(math.isfinite(x) and x > 0 for x in limits)
            or not math.isfinite(self.depth_m)
            or not math.isfinite(self.exit_m)
            or self.exit_m >= self.depth_m
            or self.dwell < 2
        ):
            raise ValueError("limits or hysteresis")

    @property
    def dwell(self):
        return math.ceil(self.dwell_s * self.hz - 1e-10)


@dataclass(frozen=True)
class Interval:
    # knee top minus hip crease. Extension errors are absolute, both hips then knees.
    depth: tuple[float, float]
    extension: tuple[float, float, float, float]
    torso_speed: float
    slip: float  # peak displacement from initial placement, never rebase
    feet: tuple[bool, bool]  # whole interval, includes heel
    physical: bool  # includes solver health, assistance, penetration and stops
    fell: bool
    supported: bool  # only permitted supports used
    bar_speed: float | None = None
    retained: bool | None = None
    depth_max: tuple[float, float] | None = None  # omitted only for a point sample


@dataclass(frozen=True)
class Event:
    tick: int
    status: str
    bottom: bool
    locked: int
    reward: int | None

    @property
    def bootstrap(self):
        return self.status in ("down", "up")


class Judge:
    def __init__(self, spec):
        self.spec = spec
        self.admitted = False
        self.tick = self.count = self.lock = 0
        self.bottom = self.active = self.ended = False

    def step(self, x, *, command=False):
        if command and not self.admitted:
            raise RuntimeError("waiting interval required")
        if self.ended or (command and self.active):
            raise RuntimeError("episode boundary")
        s = self.spec
        self.active |= command
        self.tick += int(self.active)

        def event(status, reward):
            self.ended = status not in ("waiting", "down", "up")
            return Event(self.tick, status, self.bottom, self.lock, reward)

        bar = s.bar_m_s is not None
        if (
            not x.physical
            or x.depth is None
            or x.extension is None
            or x.feet is None
            or len(x.depth) != 2
            or len(x.extension) != 4
            or len(x.feet) != 2
            or any(
                type(v) is not bool for v in (*x.feet, x.fell, x.physical, x.supported)
            )
            or bar != (x.bar_speed is not None)
            or (bar and type(x.retained) is not bool)
            or (not bar and x.retained is not None)
        ):
            return event("invalid", None)
        magnitudes = (
            *x.extension,
            x.torso_speed,
            x.slip,
            *([x.bar_speed] if bar else []),
        )
        if (
            not all(t is not None and math.isfinite(t) for t in (*x.depth, *magnitudes))
            or min(magnitudes) < 0
        ):
            return event("invalid", None)
        upper = x.depth if x.depth_max is None else x.depth_max
        if (
            not isinstance(upper, (list, tuple))
            or len(upper) != 2
            or any(
                not isinstance(a, (int, float))
                or isinstance(a, bool)
                or not math.isfinite(a)
                or a < b
                for a, b in zip(upper, x.depth)
            )
        ):
            return event("invalid", None)
        standing = (
            max(x.extension) <= s.extension_rad
            and x.torso_speed <= s.torso_rad_s
            and (not bar or x.bar_speed <= s.bar_m_s)
            and max(upper) <= s.exit_m
        )
        if (
            x.fell
            or x.retained is False
            or not all(x.feet)
            or not x.supported
            or x.slip > s.slip_m
        ):
            reason = "fall" if x.fell else "drop" if x.retained is False else "support"
            return event(
                reason if self.active else "rejected", -5 if self.active else 0
            )
        if not self.active:
            self.admitted = standing
            return event("waiting" if standing else "rejected", 0)
        bonus = 0
        if not self.bottom:
            # Exit threshold applies to recovery only. Never count the dead band.
            self.count = self.count + 1 if min(x.depth) >= s.depth_m else 0
            if self.count >= s.dwell:
                self.bottom = True
                bonus = 2
        self.lock = self.lock + 1 if self.bottom and standing else 0
        if self.lock == s.hz // 2:
            return event("success", 8)
        if self.tick == 6 * s.hz:
            return event("timeout", bonus - 2)
        return event("up" if self.bottom else "down", bonus)
