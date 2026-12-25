"""Join a certified interval with the live substep vetoes. Never use center depth for scoring."""

import math
from dataclasses import dataclass, replace

from squat_judge import Interval, Judge
from support_clock import with_support


@dataclass(frozen=True)
class Review:
    calibration: str
    tick: int
    interval: Interval
    # (absolute post-step index, left depth in metres, right depth in metres)
    depth_samples: tuple[tuple[int, float, float], ...] = ()

    def certified(self, steps):
        from numbers import Real

        if len(self.depth_samples) != steps:
            raise ValueError("depth coverage")
        for i, row in enumerate(self.depth_samples, 1):
            if (
                len(row) != 3
                or type(row[0]) is not int
                or row[0] != (self.tick - 1) * steps + i
                or any(
                    not isinstance(v, Real)
                    or isinstance(v, bool)
                    or not math.isfinite(v)
                    for v in row[1:]
                )
            ):
                raise ValueError("depth samples")
        lo = tuple(float(min(row[k] for row in self.depth_samples)) for k in (1, 2))
        hi = tuple(float(max(row[k] for row in self.depth_samples)) for k in (1, 2))
        x = self.interval
        if tuple(x.depth) != lo or (
            x.depth_max is not None and tuple(x.depth_max) != hi
        ):
            raise ValueError("depth summary")
        return replace(x, depth=lo, depth_max=hi)


@dataclass(frozen=True)
class Rules:
    min_total_N: float
    min_rear_N: float
    max_floor_mm: float
    max_lumbar_rad: float
    span_m: float
    gamma: float

    def __post_init__(self):
        if (
            not all(math.isfinite(x) and x > 0 for x in vars(self).values())
            or self.gamma > 1
        ):
            raise ValueError("rules")


@dataclass(frozen=True)
class Transition:
    status: str
    reward: float | None
    terminated: bool
    truncated: bool
    bootstrap: bool
    eligible: bool
    tick: int
    phi: float


class Stream:
    def __init__(self, spec, rules, ms):
        if spec.hz != 100 or ms not in (0.25, 0.5, 1):
            raise ValueError("clock")
        self.judge = Judge(spec)
        self.rules = rules
        self.steps = int(10 / ms)
        self.tick = 0
        self.phi = 0.0
        self.closed = False

    def step(self, info, review, *, command=False, stop=False, end=False):
        if self.closed:
            raise RuntimeError("reset required")
        self.closed = True
        self.tick += 1
        if stop or info.get("invalid_reason"):
            return Transition(
                "invalid", None, True, False, False, False, self.tick, 0.0
            )
        if (
            not isinstance(review, Review)
            or review.calibration != self.judge.spec.calibration
            or review.tick != self.tick
        ):
            raise ValueError("missing or stale interval")
        if info["substep"] != self.tick * self.steps or not math.isclose(
            info["time_s"], self.tick / 100, abs_tol=1e-10, rel_tol=0
        ):
            raise ValueError("clock mismatch")
        rules = self.rules
        x = review.certified(self.steps)
        rows = info["support"]
        diag = info["diagnostic"]
        x = with_support(
            x,
            rows,
            tick=self.tick,
            steps=self.steps,
            min_total_N=rules.min_total_N,
            min_rear_N=rules.min_rear_N,
        )
        fields = (
            "hip_peak_rad",
            "knee_peak_rad",
            "max_move_mm",
            "torso_peak_rad_s",
            "floor_peak_mm",
        )
        if any(not math.isfinite(r[k]) or r[k] < 0 for r in rows for k in fields):
            raise ValueError("bad peaks")
        by = {r["side"]: r for r in rows}
        physical = (
            x.physical is True
            and math.isfinite(diag["lumbar_margin_rad"])
            and diag["lumbar_margin_rad"] >= 0
            and 0 <= diag["lumbar_coupling_rad"] <= rules.max_lumbar_rad
            and diag["lumbar_stops"] == 0
            and max(r["floor_peak_mm"] for r in rows) <= rules.max_floor_mm
        )
        joint = tuple(by[s][k] for k in fields[:2] for s in "lr")
        prev = (*x.extension, x.slip, x.torso_speed)
        if len(prev) != 6 or not all(math.isfinite(z) and z >= 0 for z in prev):
            raise ValueError("invalid interval")
        x = replace(
            x,
            physical=bool(physical),
            extension=tuple(max(a, b) for a, b in zip(x.extension, joint, strict=True)),
            slip=max(x.slip, max(r["max_move_mm"] for r in rows) / 1000),
            torso_speed=max(x.torso_speed, max(r["torso_peak_rad_s"] for r in rows)),
        )
        e = self.judge.step(x, command=command)
        terminal = self.judge.ended
        self.closed = bool(terminal or end)
        if e.status in ("invalid", "waiting", "rejected"):
            return Transition(
                e.status,
                None,
                terminal,
                bool(end and not terminal),
                False,
                False,
                self.tick,
                0.0,
            )
        depths = x.depth_max if e.bottom else x.depth
        margins = [(v - self.judge.spec.depth_m) / rules.span_m for v in depths]
        fraction = [min(1.0, max(0.0, -v)) for v in margins]
        new = (
            0.0
            if terminal
            else (1.0 + min(fraction) if e.bottom else 1.0 - max(fraction))
        )
        reward = e.reward + rules.gamma * new - self.phi
        self.phi = new
        return Transition(
            e.status,
            reward,
            terminal,
            bool(end and not terminal),
            e.bootstrap,
            True,
            self.tick,
            new,
        )


class Episode:
    """CPU only, no automatic reset. The caller supplies an independent calibrated reviewer."""

    def __init__(self, session, spec, rules, reviewer):
        if not session.squat or not callable(reviewer) or spec.bar_m_s is not None:
            raise ValueError("requires unloaded squat session and reviewer")
        self.session = session
        self.spec = spec
        self.rules = rules
        self.reviewer = reviewer
        self.stream = None

    def checkpoint(self):
        from dataclasses import asdict

        from body_checkpoint import checksum

        if self.stream is None or self.stream.closed:
            raise RuntimeError("no open episode")
        j = self.stream.judge
        data = {
            "depth_schema": "poststep-bilateral-v1",
            "physics": self.session.checkpoint(),
            "spec": asdict(self.spec),
            "rules": asdict(self.rules),
            "phi": self.stream.phi,
            "tick": self.stream.tick,
            "judge": {k: v for k, v in vars(j).items() if k != "spec"},
        }
        return {"data": data, "checksum": checksum(data)}

    def reset(self, *, snapshot=None):
        self.close()
        if snapshot is not None:
            from dataclasses import asdict

            from body_checkpoint import checksum

            data = snapshot["data"]
            if (
                data.get("depth_schema") != "poststep-bilateral-v1"
                or checksum(data) != snapshot["checksum"]
                or data["spec"] != asdict(self.spec)
                or data["rules"] != asdict(self.rules)
            ):
                raise ValueError("configuration")
            stream = Stream(self.spec, self.rules, self.session.args[2])
            j = stream.judge
            if (
                set(data["judge"]) != set(vars(j)) - {"spec"}
                or data["judge"]["ended"]
                or data["tick"] * stream.steps != data["physics"]["data"]["step"]
            ):
                raise ValueError("invalid task boundary")
            for k, v in data["judge"].items():
                setattr(j, k, v)
            stream.tick = data["tick"]
            stream.phi = data["phi"]
            obs = self.session.reset(snapshot=data["physics"])
            self.stream = stream
            return obs
        obs = self.session.reset()
        self.stream = Stream(self.spec, self.rules, self.session.args[2])
        return obs

    def close(self):
        self.session.close()
        self.stream = None

    def step(self, action, *, command=False):
        from copy import deepcopy

        if self.stream is None:
            raise RuntimeError("reset required")
        try:
            obs, stop, end, info = self.session.step(action)
            review = None if stop else self.reviewer(deepcopy(obs), deepcopy(info))
            event = self.stream.step(info, review, command=command, stop=stop, end=end)
            if event.terminated or event.truncated:
                self.close()
            return obs, event, info
        except BaseException:
            self.close()
            raise
