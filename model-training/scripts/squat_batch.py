"""Collect one unloaded Episode without optimization. No reset across a batch.

actor(obs) returns mean and log standard deviation of a diagonal Normal.
critic(obs) returns a scalar. Both functions must be frozen during collection.
Only raw Normal samples are used in the probability ratio. The deterministic
sigmoid maps them to named excitations. Never invert a saturated excitation.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit


@dataclass(frozen=True)
class Result:
    status: str
    tick: int
    batch: dict | None
    names: tuple
    calibration: str


def observation(obs, width, start, target, bottom):
    keys = ("qpos", "qvel", "activation")
    if set(obs) != set(keys):
        raise ValueError("observation fields")
    parts = [np.asarray(obs[k], float) for k in keys]
    if any(a.ndim != 1 or not a.size or not np.isfinite(a).all() for a in parts):
        raise ValueError("state")
    a = parts[-1]
    if len(a) != width or np.any((a < 0) | (a > 1)):
        raise ValueError("activation")
    return np.concatenate([*parts, [float(start), target, float(bottom)]])


def log_density(raw, mean, log_std):
    """Joint log density in raw action space. No clipping or per-dimension mean."""
    arrays = [np.asarray(x, float) for x in (raw, mean, log_std)]
    raw, mean, log_std = arrays
    if not raw.ndim or not raw.size or any(
        x.shape != raw.shape or not np.isfinite(x).all() for x in arrays
    ):
        raise ValueError("distribution")
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        std = np.exp(log_std)
        z = (raw - mean) / std
        return -0.5 * (z**2 + 2 * log_std + np.log(2 * np.pi)).sum(axis=-1)


def advantages(rewards, values, final_value, gamma, lam):
    """One uninterrupted active trajectory. Caller passes zero at true terminal."""
    r, v = np.asarray(rewards, float), np.asarray(values, float)
    if (
        r.shape != v.shape or r.ndim != 1 or not r.size
        or not np.isfinite(np.r_[r, v, final_value]).all()
        or not 0 < gamma <= 1 or not 0 <= lam <= 1
    ):
        raise ValueError("GAE inputs")
    delta = r + gamma * np.r_[v[1:], final_value] - v
    a = delta.copy()
    for i in range(len(a) - 2, -1, -1):
        a[i] += gamma * lam * a[i + 1]
    if not np.isfinite(a).all():
        raise ValueError("GAE result")
    return a


def scalar(critic, obs):
    y = np.asarray(critic(obs.copy()), dtype=float)
    if y.ndim or not np.isfinite(y):
        raise ValueError("critic")
    return float(y)


def collect(episode, names, actor, critic, rng, *, lam):
    """First unscored interval uses the reset activation. No external forces.

    A rejected start or any physically invalid interval quarantines this rollout.
    Valid falls/support failures and the task deadline still count. An external
    horizon bootstraps on its final state and never on a reset observation.
    """
    session = episode.session
    if getattr(session, "full_domain", False) is not True:
        raise ValueError("native collection requires full joint range checks")
    names = tuple(names)
    if not names or len(set(names)) != len(names) or any(
        not isinstance(n, str) or not n.strip() for n in names
    ):
        raise ValueError("named controls")
    width = len(names)
    target = episode.spec.depth_m
    gamma = episode.rules.gamma
    if not 0 < gamma <= 1 or not 0 <= lam <= 1:
        raise ValueError("discount")
    calibration = episode.spec.calibration

    layout = None

    def state(obs, start, bottom):
        nonlocal layout
        if tuple(session.names) != names:
            raise ValueError("action order")
        vector = observation(obs, width, start, target, bottom)
        shape = tuple(len(obs[k]) for k in ("qpos", "qvel", "activation"))
        if layout is not None and layout != shape:
            raise ValueError("state layout")
        layout = shape
        return vector

    try:
        obs = episode.reset()
        state(obs, False, False)
        obs, event, _ = episode.step(obs["activation"].copy())
        if event.status != "waiting" or event.truncated or event.terminated:
            return Result(event.status, event.tick, None, names, calibration)
        x = state(obs, True, False)
        data = {k: [] for k in (
            "obs", "raw", "excitation", "old_logp", "value", "reward",
            "terminated", "truncated", "bootstrap", "tick", "status",
        )}
        while True:
            mu, ls = (np.asarray(q, float) for q in actor(x.copy()))
            if mu.shape != (width,) or ls.shape != (width,):
                raise ValueError("policy layout")
            with np.errstate(over="raise", invalid="raise", under="raise"):
                raw = mu + np.exp(ls) * rng.standard_normal(width)
            logp = log_density(raw, mu, ls)
            u = expit(raw)
            value = scalar(critic, x)
            obs, event, _ = episode.step(u.copy(), command=not data["tick"])
            if not event.eligible:
                return Result(event.status, event.tick, None, names, calibration)
            if (
                event.tick != len(data["tick"]) + 2
                or event.bootstrap == event.terminated
                or (event.truncated and event.terminated)
                or not np.isfinite(event.reward)
            ):
                raise ValueError("transition")
            row = (
                x, raw, u, logp, value, event.reward, event.terminated,
                event.truncated, event.bootstrap, event.tick, event.status,
            )
            for key, item in zip(data, row, strict=True):
                data[key].append(item)
            bottom = event.status in ("up", "success")
            x = state(obs, False, bottom)
            if event.terminated or event.truncated:
                break
        final = scalar(critic, x) if event.bootstrap else 0.0
        batch = {key: np.asarray(v) for key, v in data.items()}
        batch["next_obs"] = np.vstack((batch["obs"][1:], x))
        batch["advantage"] = advantages(
            batch["reward"], batch["value"], final, gamma, lam
        )
        batch["return"] = batch["advantage"] + batch["value"]
        if not np.isfinite(batch["return"]).all():
            raise ValueError("return")
        return Result(event.status, event.tick, batch, names, calibration)
    finally:
        episode.close()
