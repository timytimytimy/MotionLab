"""Causal correlated actuator exploration. No target, joint or phase labels."""

import math

import numpy as np
import torch

from motionlab.body.physics import arms, basis, gains

RHO = math.exp(-0.010 / 0.050)  # 50 ms decay time, 10 ms control


def matched_scale(steps=5):
    """Match initial variance of a sum of AR(1) innovations to white noise."""
    var = steps + 2 * sum((steps - lag) * RHO**lag for lag in range(1, steps))
    return math.sqrt(steps / var)


def pose_frame(m, d, common):
    """A full-rank noise law uses this low-rank subspace plus its complement."""
    arm = arms(m, d, basis(m, d))[:, 6:]
    gain = gains(m, d)
    # Activation headroom and current tension reweight directions, not means.
    headroom = 0.5 + np.sqrt(np.maximum(d.act * (1 - d.act), 0))
    tension = abs(d.actuator_force) / np.maximum(gain, 1)
    signed = arm * (gain * headroom / np.sqrt(1 + tension))[:, None]
    # Unsigned columns permit shared increases/decreases across antagonists.
    frame = np.abs(signed) if common else signed
    return np.linalg.qr(frame, mode="reduced")[0].astype("f")


class Exploration:
    def __init__(self, mode, seed):
        self.dynamic = mode in ("dynamic", "combined")
        self.temporal = mode in ("persist", "combined", "matched")
        self.rng = np.random.default_rng(seed)
        self.frames = None

    def sample(self, net, env, mu, rng, prev):
        if self.dynamic:
            if self.frames is None:
                self.frames = np.empty((len(mu), *net.q.shape), dtype="f")
            for i in np.flatnonzero(env.age % 5 == 0):
                self.frames[i] = pose_frame(env.m, env.ds[i], self.rng.random() < 0.25)
            frame = torch.tensor(self.frames)
        else:
            frame = None
        rho = torch.zeros((len(mu), 1), dtype=mu.dtype)
        fresh = net.sample(torch.zeros_like(mu), rng, frame)
        if self.temporal and prev is not None:
            rho[env.age != 0] = RHO
            fresh = rho * prev + (1 - rho.square()).sqrt() * fresh
        return mu + fresh, rho, frame


def conditional(x, rho, n):
    """Remove the previous raw action (or mean), standardize conditional variance."""
    return (x - rho * x.roll(n, 0)) / (1 - rho.square()).sqrt()


def policy_stats(net, d, old_std, mu):
    if "rho" not in d:
        return net.stats(d["raw"], d["mu"], old_std, mu)
    rho, n = d["rho"], d["width"]
    raw = d["raw"] - d["pulse"] if "pulse" in d else d["raw"]
    cmd, old, new = [conditional(x, rho, n) for x in (raw, d["mu"], mu)]
    log_scale = 0.0
    if "innovation_scale" in d:
        scale = d["innovation_scale"]
        log_scale = scale.log().mean()
        axis = d.get("pair_axis")
        stretch = d.get("pair_stretch", 1.0)

        # Use residuals to avoid dividing the (large) mean and action separately.
        def whiten(residual):
            residual = residual / scale
            if axis is not None:
                residual = (
                    residual
                    + (1.0 / stretch - 1)
                    * (residual * axis).sum(1, keepdim=True)
                    * axis
                )
            return residual

        cmd, new = whiten(cmd - old), whiten(new - old)
        old = torch.zeros_like(cmd)
        log_scale += math.log(stretch) / cmd.shape[1]
    ratio, kl, entropy = net.stats(cmd, old, old_std, new, d.get("frames"))
    return ratio, kl, entropy + 0.5 * torch.log1p(-rho.square()).mean() + log_scale
