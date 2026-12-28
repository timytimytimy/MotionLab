"""Policy-side implementation of the switches declared in mix_plan."""

import numpy as np
import torch

from motionlab.experiments.studies._shared.coach import Coach, _imbalance
from motionlab.experiments.studies._shared.exploration import (
    RHO,
    matched_scale,
    pose_frame,
)
from motionlab.experiments.studies._shared.intervention import muscle_groups
from motionlab.experiments.studies._shared.mix_plan import STRETCH


class MixCoach(Coach):
    """The two extra rewards do not replace the old brake or change the reset pool."""

    def __init__(self, recipe, n):
        super().__init__("C", n)
        self.recipe = recipe
        self.measured_peak = np.zeros(n)
        self.turn_events = []

    def reset(self, i):
        super().reset(i)
        self.measured_peak[i] = 0

    def step(self, prev, cur, goal, age, rows, ref, fail, done, completed):
        extra = {}
        if self.recipe.early:
            extra["anticipation"] = self._anticipatory_brake(prev, cur, goal, fail)
        if self.recipe.correction:
            diff = _imbalance(prev) - _imbalance(cur)
            refund = np.minimum(self.debt, np.maximum(diff, 0))
            charge = np.maximum(-diff, 0)
            self.debt += charge - refund
            extra["correction"] = 0.5 * (0.8 * refund * ~fail - charge)
        result = super().step(prev, cur, goal, age, rows, ref, fail, done, completed)
        self.measured_peak = np.maximum(self.measured_peak, cur["depth"])
        # Capture rare standing turns before reset. A training reward can occur
        # before reaching the requested depth or after overshooting it.
        elapsed = age - self.turn_age
        roles = ref.phase[rows] if self.reset_roles is None else self.reset_roles
        watching = (roles == 0) & self.turned & (self.turn_age >= 0) & (elapsed <= 20)
        for i in np.flatnonzero(watching & (done | (elapsed == 0) | (elapsed == 20))):
            self.turn_events.append(
                {
                    "lane": int(i),
                    "goal_mm": float(goal[i]),
                    "age_ms": int(age[i]) * 10,
                    "after_turn_ms": int(elapsed[i]) * 10,
                    "peak_mm": float(self.measured_peak[i]),
                    "depth_mm": float(cur["depth"][i]),
                    "up_mm_s": float(cur["v"][i, 2]),
                    "drift_mm": float(np.abs(cur["xy"][i]).max()),
                    "slip_mm": float(np.linalg.norm(cur["foot"][i], axis=1).max()),
                    "failed": bool(fail[i]),
                    "ended": bool(done[i]),
                }
            )
        return result | extra


def directions(m):
    groups = muscle_groups(m)
    d = torch.zeros(2, m.nu)
    d[:, groups["Q"]] = 1.0
    d[0, groups["H"]] = -1.0
    d[1, groups["G"]] = 1.0
    return torch.nn.functional.normalize(d, dim=1)


def trace_scale(net, frame, axis):
    # Preserve the trace of the innovation covariance at collection time.
    # The scale is held fixed when comparing old and new conditional policies.
    a, b = net.sigmas().square()
    n, k = net.q.shape
    energy = (n - k) * a + k * b
    projected = net.projection(axis, frame)[0].square().sum(1, keepdim=True)
    variance = a + (b - a) * projected
    return (energy / (energy + (STRETCH**2 - 1) * variance)).sqrt()


class MixNoise:
    """Anisotropic innovations, recorded before clipping, with no directional mean."""

    def __init__(self, m, recipe, seed, n):
        self.recipe = recipe
        self.directions = directions(m)
        self.rng = np.random.default_rng(seed)
        self.choice = np.zeros(n, int)
        self.basis = None
        self.scales = []
        self.axes = []

    def sample(self, net, env, mu, rng, prev):
        cfg = self.recipe
        age = getattr(env, "noise_age", env.age)
        fresh = np.flatnonzero(age % 5 == 0)
        frame = None
        if cfg.dynamic:
            if self.basis is None:
                self.basis = np.empty((len(mu), *net.q.shape), dtype="f")
            for i in fresh:
                self.basis[i] = pose_frame(env.m, env.ds[i], False)
            frame = torch.tensor(self.basis)
        z = net.sample(torch.zeros_like(mu), rng, frame)
        scale = mu.new_ones(len(mu), 1)
        if cfg.pair:
            self.choice[fresh] = self.rng.integers(2, size=len(fresh))
            axis = self.directions[self.choice]
            self.axes.append(axis)
            scale *= trace_scale(net, frame, axis)
            z = z + (STRETCH - 1) * (z * axis).sum(1, keepdim=True) * axis
        if cfg.phase:
            progress = torch.as_tensor(env.peak / env.goal, dtype=mu.dtype)[:, None]
            scale *= 0.25 + 0.75 * (progress / 0.6).clamp(0, 1)
        rho = mu.new_zeros((len(mu), 1))
        if cfg.memory:
            scale *= matched_scale()
            if prev is not None:
                rho[age != 0] = RHO
        self.scales.append(scale)
        offset = (1 - rho.square()).sqrt() * scale * z
        if prev is not None:
            offset += rho * prev
        return mu + offset, rho, frame

    def finish(self, data):
        data["innovation_scale"] = torch.cat(self.scales)
        self.scales.clear()
        if self.axes:
            data["pair_axis"] = torch.cat(self.axes)
            data["pair_stretch"] = STRETCH
            self.axes.clear()


class PulseNoise(MixNoise):
    """A random, sign-balanced additive pulse. Never fed back into AR memory."""

    def __init__(self, m, recipe, seed, n):
        super().__init__(m, recipe, seed, n)
        self.pulse_rng = np.random.default_rng(seed + 51)
        self.current = torch.zeros(n, m.nu)
        self.offsets = []

    def sample(self, net, env, mu, rng, prev):
        from motionlab.experiments.studies._shared.mix_plan import PULSE

        cmd, rho, frame = super().sample(net, env, mu, rng, prev)
        start = np.flatnonzero(
            getattr(env, "noise_age", env.age) % PULSE["width_steps"] == 0
        )
        if len(start):
            progress = np.clip(env.peak[start] / env.goal[start] / 0.6, 0, 1)
            p = PULSE["probability"] * (0.25 + 0.75 * progress)
            draw = self.pulse_rng.random(len(start))
            signed = np.where(draw < p / 2, 1.0, np.where(draw < p, -1.0, 0.0))
            axis = self.directions[self.choice[start]].sign()
            self.current[start] = (
                axis
                * torch.tensor(signed[:, None], dtype=mu.dtype)
                * PULSE["amplitude"]
            )
        self.offsets.append(self.current.clone())
        return cmd + self.current, rho, frame

    def finish(self, data):
        super().finish(data)
        data["pulse"] = torch.cat(self.offsets)
        self.offsets.clear()


def sampler(m, name, seed, n):
    from motionlab.experiments.studies._shared.mix_plan import RECIPES

    if name == "base":
        return None
    cls = PulseNoise if name == "pulse" else MixNoise
    return cls(m, RECIPES[name], seed, n)
