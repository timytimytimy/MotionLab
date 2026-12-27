"""Additive 100 Hz squat rewards. State is local to a task cycle, not the body reset."""

import numpy as np


def reward(prev, cur, goal, peak, recovered, hold, u, last, fail):
    """Return weighted per-environment terms, actual peak mm, best recovery and hold steps.

    The caller marks the first failure (including any 2 ms loss of support) and
    ends that sample. Reset the three counters only at a fresh task cycle.
    Position is in mm, speed in mm/s, orientation in degrees and support in N.
    Knee return is a binary completion check, never a target trajectory.
    """
    goal = np.asarray(goal, dtype=float)
    if np.any(~np.isfinite(goal)) or np.any(goal <= 0):
        raise ValueError("goal must be finite and positive")
    depth = cur["depth"]
    fail = np.broadcast_to(np.asarray(fail, dtype=bool), depth.shape)
    new_peak = np.maximum(peak, depth)
    old_fraction = np.clip(peak / goal, 0, 1)
    fraction = np.clip(new_peak / goal, 0, 1)
    new_recovered = np.maximum(
        recovered, np.clip(fraction - np.maximum(depth, 0) / goal, 0, 1)
    )
    drift = np.max(np.abs(cur["xy"]), axis=1)
    slip = np.linalg.norm(cur["foot"], axis=2).max(axis=1)
    support = cur["support"]
    safe = ~fail & (drift < 30) & (slip < 30) & (np.min(support, axis=1) > 0)
    speed = np.abs(cur["v"][:, 2])
    standing = (
        safe
        & (np.abs(depth) <= 10)
        & (speed < 60)
        & (np.abs(cur["knee"]).max(axis=1) < 5)
        & (new_recovered > 0)
    )
    new_hold = np.where(standing, hold + 1, 0)

    # Incremental records, so oscillation or resting at depth cannot collect task
    # credit repeatedly. Hold credit is lost if the return breaks before reset.
    descend = fraction - old_fraction
    ascend = new_recovered - recovered
    old_credit = recovered * np.minimum(hold / 50, 1)
    new_credit = new_recovered * np.minimum(new_hold / 50, 1)

    # Near the bottom, penalize fast vertical motion and residual horizontal speed.
    # A braking bonus can only accompany newly achieved depth.
    proximity = np.clip((depth / goal - 0.7) / 0.3, 0, 1)
    horizontal = np.linalg.norm(cur["v"][:, :2], axis=1)
    slowing = np.clip((np.abs(prev["v"][:, 2]) - speed) / 25, 0, 1)
    brake_cost = (speed / 250) ** 2 + (horizontal / 50) ** 2
    asymmetry = (support[:, 0] - support[:, 1]) / np.maximum(support.sum(axis=1), 1)
    terms = {
        "safe": 0.004 * safe,
        "descent": 2.5 * descend * safe,
        "recovery": 3.0 * ascend * safe,
        "hold": 2.0 * (new_credit - old_credit),
        "brake": proximity
        * (0.8 * slowing * descend * safe - 0.012 * np.minimum(brake_cost, 4)),
        "overshoot": -0.02 * np.minimum((np.maximum(depth - goal - 5, 0) / 20) ** 2, 4),
        "drift": -0.008 * np.minimum((drift / 30) ** 2, 4),
        "foot": -0.008 * np.minimum((slip / 30) ** 2, 4),
        "yaw": -0.004 * np.minimum(np.mean((cur["yaw"] / 15) ** 2, axis=1), 4),
        "imbalance": -0.010 * np.minimum(asymmetry**2, 1),
        "effort": -0.003 * np.mean(u**2, axis=1),
        "smooth": -0.002 * np.minimum(np.mean(((u - last) / 0.05) ** 2, axis=1), 4),
        "failure": -10.0 * fail,
    }
    return terms, new_peak, new_recovered, new_hold


def tracking_reward(q, target, stand, valid):
    """Reward matching the current reference frame relative to holding still.

    Angles are in radians. Both actual and reference use the model's signed
    adduction coordinate, so squared differences also measure abduction error.
    10 degrees is a smooth scoring scale, not a limit on any joint.
    """

    def similarity(angles):
        error = (angles - target) / np.deg2rad(10.0)
        return np.exp(-0.5 * error**2).mean(axis=1)

    return np.where(valid, 0.02 * (similarity(q) - similarity(stand)), 0.0)
