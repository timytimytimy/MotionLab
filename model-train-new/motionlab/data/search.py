"""Train muscle actions on actual forward branches for a deeper squat.

This is an offline policy-search stage. No optimized pose, torque, force, or
activation enters a physical rollout. A command tape is a feasibility result
only. It never counts as a trained state-feedback policy.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from motionlab.body.anatomy import FEET
from motionlab.data.reference import feasibility, support_shift
from motionlab.body.anatomy import stand_state
from motionlab.infra.native_batch import NativeBatch
from motionlab.body.physics import arms, basis, gains, independent, mj, model, tangent
from motionlab.data.optimization import solve_soft_qp
from motionlab.evaluation.validation import evaluate, score


def reference(path, m, duration, hold):
    with np.load(path, allow_pickle=False) as f:
        t = int(f["duration"])
        p = f["qpos"][: t + 1]
    if not (100 <= duration <= 800 and 50 <= hold <= 200 and p.shape == (t + 1, m.nq)):
        raise ValueError("Invalid movement")
    q = CubicSpline(np.linspace(0, 1, len(p)), p)(
        np.minimum(np.arange(duration + hold + 1) / duration, 1.0)
    )
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    d = mj.MjData(m)
    com = []
    for z in q:
        d.qpos[:] = z
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        com.append(d.subtree_com[1].copy())
    com = np.array(com)
    v = np.zeros((len(q), m.nv))
    for i in range(1, len(v) - 1):
        mj.mj_differentiatePos(m, v[i], 0.02, q[i - 1], q[i + 1])
    return q, v, com, np.gradient(com, 0.01, axis=0)


def mechanics(m, d):
    mat = arms(m, d, basis(m, d))[:, 6:] * gains(m, d)[:, None]
    return np.linalg.qr(mat)[0]


def posture_targets(original, shape, offset):
    """Offline pose loss in the support frame, with world COM goals unchanged."""
    if original[0].shape != shape[0].shape or not np.allclose(
        original[0][0], shape[0][0], atol=1e-7, rtol=0
    ):
        raise ValueError("Unmatched stance reference")
    q = shape[0].copy()
    if np.shape(offset) != (2,) or not np.isfinite(offset).all():
        raise ValueError("Expected a horizontal foot offset")
    q[:, :2] += offset
    return q, shape[1], original[2], original[3]


def initial(m, x):
    d = mj.MjData(m)
    mj.mj_setState(m, d, np.r_[0.0, x], mj.mjtState.mjSTATE_FULLPHYSICS)
    d.ctrl[:] = d.act
    mj.mj_forward(m, d)
    return d


def bounded_step(seq, basis_now, trial, probe, e, v, reg):
    """Fit derivatives using delivered probes then search all available muscles.

    In a saturated muscle the requested displacement is often not the one
    that the physics engine saw. Fit the local linear model in coordinates
    of actual excitation changes. The solution is still only a candidate,
    whose score must be measured again by a real forward rollout.
    """
    z = (trial[1:] - seq) @ basis_now / probe
    z = z.reshape(len(z), -1)
    # Ridge suppresses directions rendered nearly invisible by clipping.
    pull = np.linalg.solve(z.T @ z + 0.0025 * np.eye(z.shape[1]), z.T)
    J = (e[:, 1:] - e[:, :1]) @ pull.T / probe
    D = (v[:, 1:] - v[:, :1]) @ pull.T / probe
    H = J.T @ J
    bias = J.T @ e[:, 0]

    def obj(dw):
        delta = (dw.reshape(seq.shape) @ basis_now).ravel()
        under = np.maximum(0.0, v[:, 0] + D @ delta)
        quadratic = H @ delta
        cost = (0.5 * quadratic + bias) @ delta + 0.5 * (
            under @ under + reg * (dw @ dw)
        )
        grad = (quadratic + bias + D.T @ under).reshape(len(seq), -1)
        return cost, (grad @ basis_now.T).ravel() + reg * dw

    result = minimize(
        obj,
        np.zeros(seq.size),
        jac=True,
        method="L-BFGS-B",
        bounds=np.column_stack((-seq.ravel(), 1 - seq.ravel())),
        options={"maxiter": 90, "ftol": 1.0e-10, "maxcor": 18},
    )
    return result.x.reshape(seq.shape)


def relative_height(centres):
    """Signed vertical difference per side. Coordinates are in metres."""
    if centres.shape[-2:] != (6, 3):
        raise ValueError("Expected paired hip, knee and heel positions")
    return centres[..., :2, 2] - centres[..., 2:4, 2]


def upper_shape(centres):
    """Local shoulder-to-hip and wrist-to-shoulder offsets in world axes."""
    if centres.shape[-2:] != (10, 3):
        raise ValueError("Expected lower centres followed by shoulders and wrists")
    return centres[..., 6:10, :] - np.concatenate(
        (centres[..., :2, :], centres[..., 6:8, :]), axis=-2
    )


def leg_offset(sample, target, *, relative):
    """Separate leg geometry from whole-body translation on the ground plane.

    Only hips and knees change reference frame. Heel positions, vertical
    components, COM, contact and the independent audit remain world-relative.
    """
    delta = sample[..., :6, :] - target[:6]
    if relative:
        delta[..., :4, :2] -= delta[..., 4:6, :2].mean(axis=-2, keepdims=True)
    return delta


def bottom_error(depth, height, ceiling, drop, dz, dh, axes):
    """Soft task residuals in mm if the current height errors persist.

    Inputs are measured candidate errors in metres. No predicted posture
    enters the simulation. A positive vertical COM error means less descent.
    """
    if axes not in ("depth", "hips", "both") or depth <= 0:
        raise ValueError("Invalid bottom task")
    errors = []
    if axes in ("depth", "both"):
        predicted = depth - 1000 * dz
        # ceiling = goal + 4 mm, leaving a millimetre at either end.
        errors.extend([predicted - ceiling, ceiling - 3.0 - predicted])
    if axes in ("hips", "both"):
        errors.extend((height + 1000 * dh + 1.0).T)
    return np.column_stack(errors) * np.clip(drop / depth, 0.0, 1.0)


class TaskMultipliers:
    """Projected dual updates for offline candidate scores, never motor inputs."""

    def __init__(self, windows, axes):
        if windows < 1 or axes not in ("depth", "hips", "both"):
            raise ValueError("Require task residuals")
        self.values = np.zeros((windows, 4 if axes == "both" else 2))
        self.at = None

    def begin(self, t):
        if self.at is not None and t != self.at:
            if t < self.at:
                raise ValueError("Cannot reuse task history for another episode")
            self.values[:-1] = self.values[1:].copy()
        self.at = t

    def accept(self, shifted):
        # shifted is g + lambda from the selected physical line-search trial.
        if shifted.shape != self.values.shape or not np.isfinite(shifted).all():
            raise ValueError("Incomplete task residuals")
        self.values[:] = np.maximum(shifted, 0.0)


class UntilTurn:
    """End prospective scoring once the measured target peak has passed."""

    def __init__(self, goal):
        self.goal = goal
        self.highest = -np.inf
        self.completed_at = None

    def record(self, tick, drop):
        if self.completed_at is None:
            if self.highest >= self.goal and drop < self.highest:
                self.completed_at = tick
            self.highest = max(drop, self.highest)


def tracking_bias(error, block, axes, gain=(1.0, 1.0)):
    """Estimate systematic tracking error in metres, offline, over one decision."""
    from scipy.ndimage import gaussian_filter1d

    if (
        error.ndim != 2
        or len(error) < 2
        or error.shape[1] != 3
        or not np.isfinite(error).all()
        or block < 1
    ):
        raise ValueError("Expected finite COM and paired leg heights")
    if axes not in ("none", "depth", "hips", "both"):
        raise ValueError("Unknown correction axes")
    smooth = gaussian_filter1d(error.astype(float), block, axis=0, mode="nearest")
    legs = axes in ("hips", "both")
    mask = np.array([axes in ("depth", "both"), legs, legs])
    bias = smooth * mask * [gain[0], gain[1], gain[1]]
    return bias, np.gradient(bias[:, 0], 0.01)


def outcome_gain(values, goal):
    """Learn one joint step in loss space from four real rollout outcomes."""
    settings = np.array([[1.0, 0, 0], [1.0, 1, 0], [1.0, 0, 1], [1.0, 1, 1]])
    if values.shape != (4, 2) or not np.isfinite(values).all():
        raise ValueError("Require paired COM and worst hip height for each condition")
    effect = np.linalg.lstsq(settings, values, rcond=None)[0]
    if np.linalg.matrix_rank(effect[1:]) != 2:
        raise ValueError("Independent effects were not identified")
    # Both targets are 1 mm inside the upper limits; the evaluation is unchanged.
    return np.linalg.solve(effect[1:].T, [goal + 4.0, -1.0] - effect[0])


def response_from_trials(m, source, paths, digest, goal):
    from motionlab.evaluation.replay import cycles

    samples = []
    steps = 0
    records = []
    for axis, path in zip(
        ("none", "depth", "hips", "both"), [source, *paths], strict=True
    ):
        cfg = json.loads((path / "config.json").read_text())
        if cfg.get("correction", "none") != axis or "response_gain" in cfg:
            raise ValueError("Need original, depth, hips and joint calibration trials")
        with np.load(path / "serial.npz", allow_pickle=False) as f:
            run = dict(f)
        key = hashlib.sha256(run["u"].tobytes()).hexdigest()
        if (key if axis == "none" else cfg["calibration_hash"]) != digest:
            raise ValueError("Different calibration path")
        records.append(key)
        if axis == "none":
            base = cfg
            prefix = run["u"][: cfg["prefix_ticks"]]
        elif any(
            cfg[k] != v for k, v in base.items() if k != "threads"
        ) or not np.array_equal(prefix, run["u"][: len(prefix)]):
            raise ValueError("Unmatched settings or prefix")
        audits = cycles(m, run, goal)
        row = audits[-1]
        if not all(r["pass"] for r in audits[:-1]) or row["uninterrupted_ticks"] != int(
            run["period"]
        ):
            raise ValueError("Cannot fit a response from invalid physical samples")
        samples.append(
            [
                row["physical_prefix_peak_mm"],
                max(row[f"hip_minus_knee_{s}_mm"] for s in "RL"),
            ]
        )
        steps += json.loads((path / "result.json").read_text())["steps"]
    return outcome_gain(np.asarray(samples), goal), records, steps


def measured_error(m, path, target, sent, x, goal):
    """Only an independently replayed, safe trace of the exact same attempt.

    Missing the depth band is allowed for this diagnostic. The failed actions
    never become labels, initial actions, or controls in the new search.
    """
    from motionlab.evaluation.replay import cycles

    with np.load(path / "serial.npz", allow_pickle=False) as f:
        run = dict(f)
    n = len(target[0]) - 1
    start = len(sent)
    if (
        int(run["period"]) != n
        or len(run["u"]) != start + n
        or not np.array_equal(run["states"][0], x)
        or (start and not np.array_equal(run["u"][:start], sent))
    ):
        raise ValueError("Different initial condition, prefix or cadence")
    checks = cycles(m, run, goal)
    if (
        len(checks) * n != len(run["u"])
        or not all(a["pass"] for a in checks[:-1])
        or checks[-1]["uninterrupted_ticks"] != n
    ):
        raise ValueError("Cannot calibrate from an incomplete or unsafe rollout")
    ids = [
        m.body(f"{name}_{s}").id for name in ("femur", "tibia", "calcn") for s in "rl"
    ]
    d = mj.MjData(m)

    def heights(q):
        d.qpos[:] = q[: m.nq]
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        return np.r_[d.subtree_com[1, 2], relative_height(d.xpos[ids])]

    residual = np.array(
        [
            heights(y) - heights(q)
            for y, q in zip(run["states"][start:], target[0], strict=True)
        ]
    )
    return residual, hashlib.sha256(run["u"].tobytes()).hexdigest()


def return_error(q_error, v_error, tick, duration, horizon):
    """Score the projected tracking residual, in units of the return tolerance."""
    lead = max(0.0, min(1.0, (tick - duration + 3 * horizon) / (3 * horizon)))
    return lead * (q_error + 0.01 * horizon * v_error) / np.deg2rad(5)


class Search:
    def __init__(
        self,
        m,
        x,
        ref,
        block,
        windows,
        threads,
        balance=False,
        bounded=False,
        spatial=False,
        ceiling=None,
        anticipate=False,
        band_scale=False,
        geometry=False,
        upper=False,
        relative=False,
        shape=None,
        offset=None,
        task="none",
        dual_task=False,
        until_turn=False,
        return_at=None,
        continuous_limits=False,
    ):
        self.continuous_limits = continuous_limits
        self.return_at = return_at
        self.balance = balance
        self.bounded = bounded
        self.spatial = spatial
        self.geometry = geometry
        self.upper = upper
        self.relative = relative
        self.task = task
        if until_turn and (task == "none" or ceiling is None):
            raise ValueError("A completed peak can only disable a prospective score")
        self.turn = UntilTurn(ceiling - 4.0) if until_turn else None
        self.dual = TaskMultipliers(windows, task) if dual_task else None
        self.bias = None
        if (geometry or upper or relative) and not spatial:
            raise ValueError("Relative posture needs joint centre measurements")
        self.ceiling = ceiling
        if anticipate and ceiling is None:
            raise ValueError("Projected depth needs the accuracy objective")
        self.anticipate = anticipate
        # Match the tracking loss (metres) to half the permitted 5 mm band.
        # This is a cost on candidate muscle excitations only.
        self.tracking_scale = (0.007, 0.005, 0.0025 if band_scale else 0.008)
        self.m, self.d = m, initial(m, x)
        if np.max(abs(ref[0][0] - self.d.qpos)) > 1e-6:
            raise ValueError("Start from the same standing pose")
        if shape is not None or offset is not None:
            ref = posture_targets(
                ref,
                ref if shape is None else shape,
                np.zeros(2) if offset is None else offset,
            )
        self.ref = ref
        self.block = block
        self.windows = windows
        self.steps = 0
        self.feet = [m.body(f).id for f in FEET]
        if self.spatial:
            names = ("femur", "tibia", "calcn")
            if self.upper:
                names += ("humerus", "lunate")
            self.centres = [m.body(f"{name}_{s}").id for name in names for s in "rl"]
            scratch = mj.MjData(m)
            points = []
            for q in ref[0]:
                scratch.qpos[:] = q
                mj.mj_kinematics(m, scratch)
                points.append(scratch.xpos[self.centres].copy())
            self.points = np.asarray(points)
        if task != "none":
            if not geometry or ceiling is None:
                raise ValueError("Task scores require precision and leg geometry")
            self.drops = 1000.0 * (ref[2][0, 2] - ref[2][:, 2])
            i = int(self.drops.argmax())
            self.bottom = (self.drops[i], 1000 * relative_height(self.points[i, :6]))
        self.foot0 = self.d.xpos[self.feet].copy()
        self.com0 = self.d.subtree_com[1].copy()
        self.ids = independent(m)
        self.qidx = m.jnt_qposadr[self.ids]
        self.vid, _ = tangent(m)
        self.lo, self.hi = m.jnt_range[self.ids].T
        self.size = windows * len(self.ids)
        self.tries = np.array([0.0, 0.08, 0.25, 0.55, 0.8, 1.0, 1.25])
        self.pools = {
            n: NativeBatch(m, [mj.MjData(m) for _ in range(n)], threads,
                clearance_ids=self.ids if continuous_limits else (),
                trace_limits=continuous_limits)
            for n in (1 + self.size, len(self.tries))
        }
        self.single = NativeBatch(m, [self.d], 1)

    def close(self):
        for p in [self.single, *self.pools.values()]:
            p.close()

    def simulate(self, actions, t):
        n = len(actions)
        pool = self.pools[n]
        m = self.m
        for d in pool.ds:
            mj.mj_copyData(d, m, self.d)
        eq = []
        iq = []
        if self.dual is not None:
            self.trial_terms = []
        k = 0
        if self.geometry:
            previous = relative_height(self.d.xpos[self.centres[:6]]) - relative_height(
                self.points[t, :6]
            )
            if self.bias is not None:
                previous += self.bias[0][t, 1:]
        for w in range(self.windows):
            loads = []
            extrema = []
            heads = []
            for _ in range(self.block):
                k += 1
                loads.append(pool.integrate(actions[:, w]))
                if self.continuous_limits:
                    # A violation between two 40 ms decisions is a real loss.
                    # Use the same 2 ms physics and the evaluator's head height.
                    qsub=pool.joint_trace
                    extrema.append(np.maximum(self.lo-qsub.min(1),qsub.max(1)-self.hi))
                    heads.append([d.body("head").xpos[2] for d in pool.ds])
            self.steps += n * self.block
            a = min(t + k, len(self.ref[0]) - 1)
            q = np.stack([d.qpos for d in pool.ds])
            v = np.stack([d.qvel for d in pool.ds])
            c = np.stack([d.subtree_com[1] for d in pool.ds])
            for d in pool.ds:
                mj.mj_subtreeVel(m, d)
            vel = np.stack([d.subtree_linvel[1] for d in pool.ds])
            foot = np.stack([d.xpos[self.feet] for d in pool.ds]) - self.foot0
            dst = c - self.ref[2][a]
            speed = vel - self.ref[3][a]
            if self.bias is not None:
                # More drop than requested means actual z minus target z < 0.
                # Adding that residual makes a shallower candidate preferable.
                dst[:, 2] += self.bias[0][a, 0]
                speed[:, 2] += self.bias[1][a]
            joints = q[:, self.qidx]
            flags = np.maximum(self.lo - joints, joints - self.hi)
            if self.continuous_limits:
                flags = np.max(extrema,axis=0)
                iq.append((.72 - np.min(heads,axis=0)[:,None])/.005)
            # All measurements are losses. They do not change a body's motion.
            eq.extend(
                [
                    dst / self.tracking_scale,
                    speed / [0.045, 0.035, 0.060],
                    (q[:, :3] - self.ref[0][a, :3]) / 0.03,
                    (q[:, 3:7] - self.ref[0][a, 3:7]) / 0.043,
                    (joints - self.ref[0][a, self.qidx]) / 0.10,
                    (v[:, self.vid] - self.ref[1][a, self.vid]) / 1.6,
                    foot.reshape(n, -1) / 0.009,
                ]
            )
            if (
                self.return_at is not None
                and a > self.return_at - 3 * self.block * self.windows
            ):
                dofs = self.vid[6:]
                eq.append(
                    return_error(
                        joints - self.ref[0][a, self.qidx],
                        v[:, dofs] - self.ref[1][a, dofs],
                        a,
                        self.return_at,
                        self.block * self.windows,
                    )
                )
            minimum = np.min(np.array(loads)[:, :, :, :2], axis=(0, 2))
            if self.balance:
                # A score for horizontal drift predicted from the COM error.
                # The approximation only ranks actual muscle-only trials.
                time_scale = np.sqrt(self.ref[2][a, 2] / np.linalg.norm(m.opt.gravity))
                eq.append((dst[:, :2] + time_scale * speed[:, :2]) / 0.004)
            if self.spatial:
                pos = np.stack([d.xpos[self.centres] for d in pool.ds])
                leg = leg_offset(pos, self.points[a], relative=self.relative)
                eq.append(leg.reshape(n, -1) / 0.01)
                if self.upper:
                    body = upper_shape(pos) - upper_shape(self.points[a])
                    eq.append(body.reshape(n, -1) / 0.01)
                if self.geometry:
                    # The COM alone can fall by lowering the arms and chest.
                    # Score relative leg depth and project its measured error
                    # by one horizon. No joint target is sent to the engine.
                    height = relative_height(pos[:, :6]) - relative_height(
                        self.points[a, :6]
                    )
                    if self.bias is not None:
                        height += self.bias[0][a, 1:]
                    predicted = height + self.windows * (height - previous)
                    eq.extend((height / 0.005, predicted / 0.005))
                    if self.task != "none" and (
                        not self.turn or self.turn.completed_at is None
                    ):
                        terms = bottom_error(
                            *self.bottom,
                            self.ceiling,
                            self.drops[a],
                            dst[:, 2],
                            height,
                            self.task,
                        )
                        if self.dual is not None:
                            terms += self.dual.values[w]
                            self.trial_terms.append(terms)
                        iq.append(terms)
                    previous = height
            if self.ceiling is not None:
                # Soft cost within the upper edge of the five-mm accuracy band.
                # Neither contacts nor acceptance thresholds are changed.
                excess = 1000 * (self.com0[2] - c[:, 2]) - self.ceiling
                iq.append(excess[:, None])
                if self.anticipate:
                    # Keep the current vertical velocity error for one more
                    # horizon, measured against the upcoming reference. Used
                    # solely to score simulated muscle candidates.
                    b = min(a + self.windows * self.block, len(self.ref[2]) - 1)
                    expected = (
                        self.ref[2][b, 2] + dst[:, 2] + (b - a) * 0.01 * speed[:, 2]
                    )
                    forecast = 1000 * (self.com0[2] - expected) - self.ceiling
                    iq.append(forecast[:, None])
            iq.extend(
                [
                    (abs(c[:, :2] - self.com0[:2]) - 0.022) / 0.002,
                    (np.linalg.norm(foot[:, :, :2], axis=-1) - 0.017) / 0.002,
                    (flags + 0.025) / 0.006,
                    (90.0 - minimum) / 35,
                ]
            )
        return np.column_stack(eq).T, np.column_stack(iq).T

    def optimize(self, seq, t, probe=0.015):
        if self.dual is not None:
            self.dual.begin(t)
        basis_now = mechanics(self.m, self.d)
        eye = np.eye(self.size).reshape(self.size, self.windows, -1)
        U = np.clip(
            seq + np.vstack([np.zeros_like(seq)[None], eye @ basis_now.T * probe]), 0, 1
        )
        e, v = self.simulate(U, t)
        J = (e[:, 1:] - e[:, :1]) / probe
        D = (v[:, 1:] - v[:, :1]) / probe
        reg = 2.5
        if self.bounded:
            step = bounded_step(seq, basis_now, U, probe, e, v, reg)
        else:
            C = J.T @ J + np.eye(self.size) * reg
            step = solve_soft_qp(C, J.T @ e[:, 0], v[:, 0], D, 1.0)
            step = step.reshape(self.windows, -1) @ basis_now.T
        step *= min(1.0, 0.45 / max(1e-8, abs(step).max()))
        cand = np.clip(seq + self.tries[:, None, None] * step, 0, 1)
        e, v = self.simulate(cand, t)
        cost = (
            (e**2).sum(0)
            + (np.maximum(v, 0) ** 2).sum(0)
            + reg * ((cand - seq) ** 2).sum((1, 2))
        )
        j = int(cost.argmin())
        if self.dual is not None and self.trial_terms:
            self.dual.accept(np.stack([terms[j] for terms in self.trial_terms]))
        return cand[j], float(self.tries[j]), float(cost[j] ** 0.5)

    def execute(self, u):
        loads = self.single.integrate(u[None])
        self.steps += 1
        q = self.d.qpos[self.qidx]
        drift = (self.com0 - self.d.subtree_com[1]) * 1000
        foot = (
            np.linalg.norm(
                self.d.xpos[self.feet, :2] - self.foot0[:, :2], axis=-1
            ).max()
            * 1000
        )
        return np.r_[
            drift,
            foot,
            np.degrees(np.minimum(q - self.lo, self.hi - q).min()),
            loads[0, :, :2].min(),
        ]


def initial_guess(m, ref, x, block, windows, shear=False):
    """Offline inverse dynamics initializes the optimizer, not a policy label."""
    from scipy.ndimage import gaussian_filter1d

    q, v = ref[:2]
    a = np.gradient(v, 0.01, axis=0)
    base = x[-m.na :]
    act = np.array(
        [
            feasibility(m, s, t, f, prior=base, shear=shear)
            for s, t, f in zip(q, v, a, strict=True)
        ]
    )
    act = gaussian_filter1d(act, 2, axis=0, mode="nearest")
    act[0] = base
    diff = np.diff(act, axis=0)
    mult = 0.5 + 1.5 * act[:-1]
    tau = np.where(
        diff >= 0, m.actuator_dynprm[:, 0] * mult, m.actuator_dynprm[:, 1] / mult
    )
    guess = np.clip(act[:-1] + diff / (1 - (1 - m.opt.timestep / tau) ** 5), 0, 1)
    count = (len(guess) + block - 1) // block + windows
    return (
        np.pad(guess, ((0, block * count - len(guess)), (0, 0)), mode="edge")
        .reshape(count, block, m.nu)
        .mean(1)
    )


def train(
    web,
    ref,
    out,
    duration,
    hold,
    block,
    windows,
    iterations,
    threads,
    cap,
    inverse=False,
    refresh=False,
    balance=False,
    shear=False,
    bounded=False,
    spatial=False,
    precision=False,
    prefix=None,
    previous_proposal=False,
    anticipate=False,
    band_scale=False,
    geometry=False,
    upper=False,
    calibration=None,
    correction="none",
    responses=None,
    relative=False,
    stance_shape=None,
    stance_origin=False,
    task="none",
    dual_task=False,
    until_turn=False,
    subject=None,
    return_state=False,
):
    torch_config()
    m = model() if subject is None else subject
    r = reference(ref, m, duration, hold)
    with np.load(web) as a:
        x = stand_state(m, a)
    if previous_proposal and (prefix is None or inverse or shear):
        raise ValueError(
            "Reuse only the last verified trial, without a second proposal"
        )
    if (refresh and not (inverse or previous_proposal)) or (shear and not inverse):
        raise ValueError("Invalid proposal settings")
    with np.load(ref, allow_pickle=False) as f:
        goal = float(f["goal"]) if "goal" in f else 400.0
    sent = []
    period = duration + hold
    if prefix is not None:
        from motionlab.evaluation.replay import cycles

        with np.load(prefix, allow_pickle=False) as archive:
            previous = dict(archive)
        if (
            int(previous["period"]) != period
            or not np.array_equal(previous["states"][0], x)
            or not len(previous["u"])
            or len(previous["u"]) % period
            or not all(r["pass"] for r in cycles(m, previous, goal))
        ):
            raise ValueError("Continuation needs a complete verified prefix")
        sent.extend(previous["u"])
    start = len(sent)
    if (
        ((correction != "none" or responses) and calibration is None)
        or (correction in ("hips", "both") and not geometry)
        or (calibration is not None and anticipate)
    ):
        raise ValueError("Correction needs its original measurements and objectives")
    bias = None
    measured = {}
    if calibration is not None:
        original = json.loads((calibration / "config.json").read_text())
        if (
            original["source"] != hashlib.sha256(ref.read_bytes()).hexdigest()
            or original["mujoco"] != mj.__version__
            or original["block"] != block
            or original.get("correction", "none") != "none"
        ):
            raise ValueError("Unmatched calibration conditions")
        residual, digest = measured_error(m, calibration, r, sent, x, goal)
        measured = {
            "calibration_hash": digest,
            "correction": correction,
            "calibration_steps": json.loads((calibration / "result.json").read_text())[
                "steps"
            ],
        }
        gain = (1.0, 1.0)
        if responses:
            gain, records, total = response_from_trials(
                m, calibration, responses, digest, goal
            )
            measured.update(
                calibration_steps=total,
                response_gain=gain.tolist(),
                response_trials=records,
            )
        bias = tracking_bias(residual, block, correction, gain)
    if task != "none" and (calibration or stance_shape or stance_origin or anticipate):
        raise ValueError("Bottom score requires the original movement")
    shape = offset = None
    if stance_shape or stance_origin:
        if not start or not spatial or calibration or relative:
            raise ValueError("Support alignment needs an unmodified verified prefix")
        shift = support_shift(m, previous["states"])
        if stance_origin:
            offset = shift
            measured["stance_origin"] = shift.tolist()
        if stance_shape:
            with np.load(stance_shape, allow_pickle=False) as f:
                if (
                    str(f["prefix_hash"])
                    != hashlib.sha256(previous["u"].tobytes()).hexdigest()
                    or not np.allclose(f["support_shift"], shift, atol=1e-9, rtol=0)
                    or float(f["goal"]) != goal
                ):
                    raise ValueError("Wrong support frame for this prefix")
                measured["rearward_room_mm"] = float(f["rearward_room_mm"])
            measured["stance_shape"] = hashlib.sha256(
                stance_shape.read_bytes()
            ).hexdigest()
            shape = reference(stance_shape, m, duration, hold)
    solver = Search(
        m,
        x,
        r,
        block,
        windows,
        threads,
        balance,
        bounded,
        spatial,
        goal + 4.0 if precision else None,
        anticipate,
        band_scale,
        geometry,
        upper,
        relative,
        shape,
        offset,
        task,
        dual_task,
        until_turn,
        duration if return_state else None,
    )
    solver.bias = bias
    out.mkdir(exist_ok=False, parents=True)
    cfg = {
        **measured,
        "duration": duration,
        "hold": hold,
        "block": block,
        "windows": windows,
        "iterations": iterations,
        "goal": goal,
        "threads": threads,
        "cap": cap,
        "inverse": inverse,
        "refresh": refresh,
        "balance": balance,
        "shear": shear,
        "bounded": bounded,
        "spatial": spatial,
        "precision": precision,
        "previous_proposal": previous_proposal,
        "anticipate": anticipate,
        "band_scale": band_scale,
        "geometry": geometry,
        "upper": upper,
        **({"task": task} if task != "none" else {}),
        **({"dual_task": True} if dual_task else {}),
        **({"until_turn": True} if until_turn else {}),
        **({"return_state": True} if return_state else {}),
        **({"relative": True} if relative else {}),
        "prefix_ticks": start,
        "prefix_hash": hashlib.sha256(np.asarray(sent).tobytes()).hexdigest()
        if start
        else None,
        "source": hashlib.sha256(ref.read_bytes()).hexdigest(),
        "initial": hashlib.sha256(x.tobytes()).hexdigest(),
        "mujoco": mj.__version__,
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    begin = time.monotonic()
    sequence = np.tile(x[-m.na :], (windows, 1))
    if inverse:
        proposals = initial_guess(m, r, x, block, windows, shear)
    if previous_proposal:
        # This is only an initial guess for offline optimization. All probes and
        # line searches are re-simulated from the actual end of the previous rep.
        proposals = np.pad(
            previous["u"][-period::block], ((0, windows), (0, 0)), mode="edge"
        )
    if inverse or previous_proposal:
        sequence = proposals[:windows].copy()
    metrics = []
    try:
        # Carry forward the actual velocity, activation, contacts and warm start.
        # No state is restored from a tape, even at a repetition boundary.
        for i in range(start):
            metrics.append(solver.execute(sent[i]))
            if not np.allclose(
                metrics[-1][:4], previous["metrics"][i, :4], atol=1.0e-7, rtol=0
            ):
                raise ValueError("Starting prefix was not physically reproducible")
        for t in range(0, duration + hold, block):
            for _ in range(iterations):
                sequence, alpha, cost = solver.optimize(sequence, t)
            for _ in range(min(block, duration + hold - t)):
                u = sequence[0].copy()
                sent.append(u)
                metrics.append(solver.execute(u))
                if solver.turn:
                    solver.turn.record(len(sent) - start, metrics[-1][2])
            tail = sequence[-1]
            if inverse or previous_proposal:
                k = t // block + windows
                tail = (
                    proposals[k]
                    if refresh
                    else (tail + proposals[k] - proposals[k - 1]).clip(0, 1)
                )
            sequence = np.concatenate([sequence[1:], tail[None]])
            k = len(sent) - start
            y = np.array(metrics[start:])
            if t // block % 4 == 0 or k == duration + hold:
                print(
                    k,
                    round(time.monotonic() - begin, 2),
                    solver.steps,
                    "actual",
                    y[-1, :4].round(1),
                    "target",
                    round((r[2][0] - r[2][k])[2] * 1000, 1),
                    "margin,Fz",
                    y[:, 4:].min(0).round(2),
                    "alpha",
                    alpha,
                    "cost",
                    round(cost, 2),
                    flush=True,
                )
            if (
                max(abs(y[-1, :2])) > 95
                or y[-1, 3] > 100
                or y[-1, 2] > 500
                or (cap and k >= cap)
            ):
                break
    finally:
        solver.close()
    np.savez(out / "search.npz", u=sent, metrics=metrics)
    ordered = iter(sent)
    trace = (
        evaluate(
            {"initial": x, "period": period},
            lambda d, x, i: next(ordered),
            1 + start // period,
            m,
        )
        if len(sent) - start == period
        else None
    )
    result = {
        "ticks": len(sent),
        "steps": solver.steps,
        "peak": float(y[:, 2].max()),
        **({"completed_at": solver.turn.completed_at} if solver.turn else {}),
        "seconds": time.monotonic() - begin,
    }
    if trace is not None:
        np.savez_compressed(out / "physical.npz", **trace)
        result["audit"] = score(trace, goal)
    print(result, flush=True)
    (out / "result.json").write_text(
        json.dumps(result, indent=2, default=lambda x: x.item())
    )


def torch_config():
    import torch

    torch.set_num_threads(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["web", "ref", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--inverse", action="store_true")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--balance", action="store_true")
    p.add_argument("--shear", action="store_true")
    p.add_argument("--bounded", action="store_true")
    p.add_argument("--spatial", action="store_true")
    p.add_argument("--precision", action="store_true")
    p.add_argument("--prefix", type=Path)
    p.add_argument("--previous-proposal", action="store_true")
    p.add_argument("--anticipate", action="store_true")
    p.add_argument("--band-scale", action="store_true")
    p.add_argument("--geometry", action="store_true")
    p.add_argument("--upper", action="store_true")
    p.add_argument("--relative", action="store_true")
    p.add_argument("--stance-shape", type=Path)
    p.add_argument("--stance-origin", action="store_true")
    p.add_argument("--dual-task", action="store_true")
    p.add_argument("--until-turn", action="store_true")
    p.add_argument("--return-state", action="store_true")
    p.add_argument("--task", choices=("none", "depth", "hips", "both"), default="none")
    p.add_argument("--calibration", type=Path)
    p.add_argument("--responses", type=Path, nargs=3, metavar=("DEPTH", "HIPS", "BOTH"))
    p.add_argument(
        "--correction", choices=("none", "depth", "hips", "both"), default="none"
    )
    for k, v in {
        "duration": 400,
        "hold": 61,
        "block": 4,
        "windows": 3,
        "iterations": 2,
        "threads": 7,
        "cap": 0,
    }.items():
        p.add_argument("--" + k, type=int, default=v)
    train(**vars(p.parse_args()))
