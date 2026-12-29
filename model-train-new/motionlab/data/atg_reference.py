"""Offline Web -> high-flexion MyoFullBody kinematics. No policy or actuator labels."""

import json
from pathlib import Path
import subprocess
import shutil
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from motionlab.body.anatomy import measurements
from motionlab.body.foot_axis import toe_axis
from motionlab.body.high_flexion import shortening
from motionlab.body.physics import basis, mj
from motionlab.data.reference import Posture


def web_guide(m, stand, *, depth, shin, rise):
    """Ask the editor to move a leg pair with the *measured* dimensions of this body."""
    b = Posture(m, stand)
    hips = b.d.xpos[b.hips]
    ankles = b.d.xpos[[m.body("talus_" + s).id for s in "rl"]]
    _, thigh, tibia, _ = measurements(m, stand)
    neck = b.d.body("cervical_spine").xpos
    body = dict(
        thigh=thigh,
        shin=tibia,
        halfHip=np.linalg.norm(hips[1] - hips[0]) / 2,
        ankleHeight=ankles[:, 2].mean(),
        ankleWidth=ankles[1, 1] - ankles[0, 1],
        torsoScale=np.linalg.norm(neck - hips.mean(0)) / 0.575,
        toe=np.mean(toe_axis(m, stand)),
    )
    request = dict(body=body, style=dict(depth=depth, shin=shin, rise=rise))
    node = shutil.which("node")
    if not node:
        raise FileNotFoundError("Node.js is required to run the Web motion generator")
    # On macOS use posix_spawn to avoid forking initialized OpenMP runtimes.
    # Python's file descriptors are non-inheritable by default.
    output = subprocess.run(
        [node, Path(__file__).with_name("web_squat.mjs")],
        close_fds=sys.platform != "darwin",
        input=json.dumps(request, allow_nan=False),
        text=True,
        check=True,
        stdout=subprocess.PIPE,
        timeout=30,
    )
    result = json.loads(output.stdout)
    frames = result.pop("frames")
    guide = {k: np.asarray([row[k] for row in frames]) for k in frames[0]}
    if len(frames) != 1 + 100 * result["duration"] or not all(
        np.isfinite(a).all() for a in guide.values()
    ):
        raise ValueError("Incomplete Web reference")
    return {**request, **result}, guide


def close_feet(body, y):
    """Project a smooth IK sample onto its original two rigid footprints."""
    m, d = body.m, body.d
    # Fix the two ankle chains and the MTP angles only. Leave trunk and arms alone.
    start = 6 + list(body.ids).index(m.joint("hip_flexion_r").id)
    body.set(y)
    for _ in range(5):
        B = basis(m, d)[:, start:]
        J, error = [], []
        for i, foot in enumerate(body.feet):
            jac = np.zeros((2, 3, m.nv))
            mj.mj_jacBody(m, d, jac[0], jac[1], foot)
            rel = body.orientation[i].reshape(3, 3) @ d.xmat[foot].reshape(3, 3).T
            error.extend(
                [body.foot0[i] - d.xpos[foot], Rotation.from_matrix(rel).as_rotvec()]
            )
            J.extend(jac @ B)
        diff = np.hstack(error)
        if np.max(np.abs(diff)) < 1e-10:
            return d.qpos.copy()
        y = y.copy()
        y[start:] += np.linalg.lstsq(np.vstack(J), diff, rcond=1e-8)[0]
        body.set(y)
    raise ValueError("Could not reconstruct both original footprints")


class WebSquat:
    """Marker constraints plus native foot, mass, joint and soft tissue geometry."""

    def __init__(self, m, stand, guide, target_mm):
        self.b = b = Posture(m, stand)
        self.guide = guide
        self.target = target_mm
        self.hand = [m.body("lunate_" + s).id for s in "rl"]
        self.shoulder = [m.body("humerus_" + s).id for s in "rl"]
        self.markers = b.hips + b.knees
        self.initial = b.d.xpos[self.markers].copy()
        self.web = guide["markers"][:, :4] - guide["markers"][0, :4]
        self.hmax = -self.web[len(self.web) // 2, 0, 2]
        self.reach0 = b.d.xpos[self.hand] - b.d.xpos[self.shoulder]
        self.reach1 = np.array([[0.515, -0.012, -0.135], [0.515, 0.012, -0.135]])
        lo, hi = m.jnt_range[b.ids].T
        self.lower = np.r_[np.full(6, -2.0), lo + 0.008]
        self.upper = np.r_[np.full(6, 2.0), hi - 0.008]
        self.arm = [6 + list(b.ids).index(m.joint("elv_angle_" + s).id) for s in "rl"]
        self.leg = [6 + list(b.ids).index(m.joint("hip_flexion_" + s).id) for s in "rl"]
        self.head = m.body("head").id
        trunk = b.d.xpos[self.shoulder].mean(0) - b.d.xpos[b.hips].mean(0)
        self.pitch0 = np.arctan2(trunk[0], trunk[2])

    def bottom(self):
        # Initial guess only. The final IK follows the actual markers and joint bounds.
        b = self.b
        n = len(self.web) // 2
        y = b.start.copy()
        y[:3] += self.web[n, :2].mean(0)
        for arm, leg in zip(self.arm, self.leg, strict=True):
            y[arm : arm + 4] = np.radians([85, 100, 0, 17])
            y[leg : leg + 6] = np.radians([112, -27, 18, self.guide["knee"][n], 27, 0])
        return self.solve(n, y, is_bottom=True)

    def solve(self, i, hint, *, is_bottom=False, init=None):
        b = self.b
        d = b.d
        f = self.guide["f"][i]
        s = np.sin(np.pi * f / 2)
        progress = -self.web[i, 0, 2] / self.hmax
        goal = self.target * progress
        want = self.initial + self.web[i]
        # Forward hand reach is a soft Cartesian target for a bar-free squat.
        # Interpolate on an arc to avoid drawing the hands through the knees.
        direction = self.reach0 * (1 - s) + self.reach1 * s
        reach = (
            direction
            / np.linalg.norm(direction, axis=1)[:, None]
            * (
                np.linalg.norm(self.reach0, axis=1)[:, None] * (1 - s)
                + np.linalg.norm(self.reach1, axis=1)[:, None] * s
            )
        )
        pitch = self.guide["pitch"][i] - self.guide["pitch"][0]

        def residual(y):
            b.set(y)
            delta, feet, _ = b.measure()
            torso = d.xpos[self.shoulder].mean(0) - d.xpos[b.hips].mean(0)
            return np.concatenate(
                (
                    feet.ravel() * 6,
                    (d.xmat[b.feet] - b.orientation).ravel() * 540,
                    (delta - [17 * progress, 0, goal]) * [0.7, 1.0, 2.0],
                    np.minimum(shortening(b) - 1.5, 0) * 3
                    if is_bottom
                    else np.zeros(2),
                    (y - hint) * (3 if is_bottom else 8),
                    y[3:6:2] * 30,
                    (y[6:9] - b.start[6:9]) * 30,
                    (d.xpos[self.markers] - want).ravel() * 45,
                    (d.xpos[self.hand] - d.xpos[self.shoulder] - reach).ravel() * 65,
                    [
                        (np.arctan2(torso[0], torso[2]) - self.pitch0 - pitch) * 6,
                        max(0.0, 0.714 - d.xpos[self.head, 2]) * 1000,
                    ],
                )
            )

        x = hint if init is None else init
        return least_squares(
            residual,
            x.clip(self.lower, self.upper),
            bounds=(self.lower, self.upper),
            ftol=1e-7,
            max_nfev=75,
        ).x

    def path(self):
        b = self.b
        end = self.bottom()
        f = self.guide["f"]
        lowest = np.flatnonzero(f == 1)
        if not len(lowest) or f[0] or f[-1] or np.any(np.diff(lowest) != 1):
            raise ValueError("Expected one complete Web squat with a bottom hold")
        values = np.tile(end, (len(f), 1))
        # Continue from standing at both ends. Ascent has its own Web knee targets.
        for start, stop in [(0, lowest[0]), (len(f) - 1, lowest[-1])]:
            order = np.linspace(start, stop, 24, dtype=int)
            nodes = [b.start]
            for i in order[1:-1]:
                a = np.sin(np.pi * f[i] / 2)
                hint = b.start + f[i] * (end - b.start)
                for k in self.arm:
                    hint[k : k + 7] = (
                        b.start[k : k + 7] + a * (end - b.start)[k : k + 7]
                    )
                seed = (
                    nodes[-1]
                    if len(nodes) == 1
                    else nodes[-1] + 0.9 * (nodes[-1] - nodes[-2])
                )
                nodes.append(self.solve(i, hint, init=seed))
            nodes.append(end)
            if start > stop:
                nodes.reverse()
                order = order[::-1]
            span = np.arange(order[0], order[-1] + 1)
            values[span] = CubicSpline(order, nodes, bc_type="clamped")(span)
        for a, z in ((0, lowest[0]), (lowest[-1], len(f) - 1)):
            smooth = gaussian_filter1d(values[a : z + 1], 5.0, axis=0, mode="nearest")
            u = np.linspace(0, 1, len(smooth))[:, None]
            blend = np.minimum(1, np.sin(np.pi * u) * 3) ** 2
            values[a : z + 1] += blend * (smooth - values[a : z + 1])
        return np.stack([close_feet(b, y) for y in values])


def sample(m, stand, guide, goal, period_cs, decision_cs, *, ik=None):
    """Archive positions on the native time grid, with the terminal partial decision."""
    if ik is None:
        ik = WebSquat(m, stand, guide, goal)
    step = round(0.01 / m.opt.timestep)
    if step != 5 or not np.isclose(step * m.opt.timestep, 0.01):
        raise ValueError("Expected five 2 ms samples per centisecond")
    movement = ik.path()
    n = len(movement) - 1
    if period_cs < n:
        raise ValueError("Period would truncate the movement")
    b = ik.b
    y = np.array([b.flat(q) for q in movement])
    frames = np.arange(period_cs * step + 1)
    q = np.tile(stand, (len(frames), 1))
    bottom = np.flatnonzero(guide["f"] == 1)
    q[bottom[0] * step : bottom[-1] * step + 1] = movement[bottom[0]]
    for start, end in ((0, bottom[0]), (bottom[-1], n)):
        knots = np.arange(start, end + 1)
        indices = np.arange(start * step, end * step + 1)
        interp = CubicSpline(knots * step, y[knots], bc_type="clamped")
        q[indices] = [close_feet(b, p) for p in interp(indices)]
    v = np.zeros((len(q), m.nv))
    for i in range(1, n * step):
        mj.mj_differentiatePos(m, v[i], 2 * m.opt.timestep, q[i - 1], q[i + 1])
    v[bottom[0] * step : bottom[-1] * step + 1] = 0
    ticks = np.r_[frames[: -1 : decision_cs * step], frames[-1]]
    return dict(
        time_s=frames * m.opt.timestep,
        qpos=q,
        qvel=v,
        decision_frames=ticks,
        web_markers_m=guide["markers"],
        web_phase=guide["f"],
        web_pitch_rad=guide["pitch"],
        web_knee_deg=guide["knee"],
    )


def next_targets(reference):
    """One row per decision, terminating at the clip's actual end without wrapping."""
    ticks = reference["decision_frames"]
    t = reference["time_s"]
    if (
        len(ticks) < 2
        or ticks[0] != 0
        or ticks[-1] != len(t) - 1
        or not np.issubdtype(ticks.dtype, np.integer)
        or np.any(np.diff(ticks) <= 0)
    ):
        raise ValueError("Invalid reference clock")
    return {
        "time_s": t[ticks[1:]],
        "dt_s": np.diff(t[ticks]),
        "points_m": reference["points_m"][ticks[1:]],
        "velocity_mps": reference["velocity_mps"][ticks[1:]],
    }
