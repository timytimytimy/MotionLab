"""Validated clip reader and offline, activation-aware reset preparation.

No command labels are emitted. Nothing here is invoked to control an episode.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from motionlab.body.anatomy import FEET, measurements
from motionlab.body.foot_axis import toe_axis
from motionlab.body.high_flexion import fingerprint
from motionlab.body.physics import independent, mj
from motionlab.body.spine import MASTER, SHARES, relative
from motionlab.data.atg_reference import next_targets
from motionlab.data.clip_store import catalogue, load_record
from motionlab.data.reference import feasibility


def partition(root, markers, split, *, slots=None):
    """Reject any attempt to train on a fixed panel, even by slot number."""
    if split not in ("train", "development", "test"):
        raise ValueError("Unknown split")
    root = Path(root)
    rows = catalogue(root)
    spec = json.loads((root / "recipe.json").read_text())
    if (
        spec["mujoco"] != mj.__version__
        or spec["markers"] != list(markers)
        or spec["dt_s"] != 0.002
        or spec["decision_s"] != 0.04
        or spec["axes"] != "forward left up"
    ):
        raise ValueError("Reference environment, axes or marker order mismatch")
    rows = [
        r
        for r in rows
        if r["case"]["split"] == split and (slots is None or r["case"]["slot"] in slots)
    ]
    if (
        not rows
        or slots is not None
        and {r["case"]["slot"] for r in rows} != set(slots)
    ):
        raise ValueError(f"Requested slots outside {split} partition")
    return rows


def intervals(clock):
    """Half-open start ranges in 40 ms decisions, never inside the final stand."""
    down, hold, up = clock
    start = round(down / 4)
    last = max(start + 1, round((down + hold) / 4))
    braking = max(2, round(start * 0.75))
    end = (down + hold + up) // 4
    limits = np.array([0, 1, braking, start, last, end])
    if np.any(np.diff(limits) <= 0):
        raise ValueError("Reference too short for the five phases")
    return limits


@dataclass
class Reference:
    row: dict
    q: np.ndarray
    v: np.ndarray
    acceleration: np.ndarray
    standing: np.ndarray
    condition: np.ndarray
    feet: np.ndarray
    spine: np.ndarray
    points: np.ndarray
    velocity: np.ndarray
    com: np.ndarray
    lumbar: np.ndarray
    bounds: np.ndarray
    peak: np.ndarray
    # Optional 10 ms measurements. All reset indices remain on the 40 ms grid.
    feedback: tuple[np.ndarray, ...] | None = None

    @property
    def steps(self):
        return len(self.q) - 1

    def initial(self, m, index):
        """The inverse solution seeds muscle state at reset, never a control signal."""
        if not 0 <= index < self.steps:
            raise ValueError("A start requires a next frame")
        if index == 0:
            return self.standing.copy()
        ids = independent(m)
        if tuple(m.joint(i).name for i in ids[:3]) != MASTER:
            raise ValueError("Unexpected lumbar chart")
        scale = np.ones(6 + len(ids))
        scale[6:9] = SHARES[0]
        a = feasibility(
            m,
            self.q[index],
            self.v[index],
            self.acceleration[index],
            coordinate_scale=scale,
            prior=self.standing[-m.na :],
        )
        if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1 or not a.any():
            raise ValueError("Invalid activation at phase reset")
        return np.r_[self.q[index], self.v[index], a]


def prepare(m, root, row, *, feedback=False):
    if (
        row["physics"] != fingerprint(m)
        or not row["reference_only"]
        or row["actuators"] != m.na
        or m.na != 354
        or m.opt.timestep != 0.002
    ):
        raise ValueError("Teaching and live body must match")
    a = load_record(root, row)
    t = a["decision_frames"]
    next_frame = next_targets(a)
    if not np.all(np.diff(t) == 20) or not np.allclose(
        next_frame["dt_s"], 0.04, atol=1e-12, rtol=0
    ):
        raise ValueError("Expected a uniform 20 substep control interval")
    q, v = a["qpos"], a["qvel"]
    stand = np.r_[q[0], v[0], a["standing_activation"]]
    d = mj.MjData(m)
    d.qpos[:] = q[0]
    mj.mj_forward(m, d)
    feet = d.xpos[[m.body(k).id for k in FEET], :2].copy()
    condition = np.r_[measurements(m, stand), toe_axis(m, stand)]
    limits = intervals(row["case"]["clock_cs"])
    if limits[-1] + 15 != len(t) - 1 or not np.allclose(
        a["com_m"][0], d.subtree_com[1], atol=1e-9, rtol=0
    ):
        raise ValueError("Missing final hold or incompatible standing reference")
    acc = np.gradient(v, m.opt.timestep, axis=0)[t]
    dense = None
    if feedback:
        # Read the measured frames, never interpolate or repeat a 40 ms target.
        idx = np.arange(0, len(q), 5)
        if idx[-1] != len(q) - 1 or not np.array_equal(idx[::4], t):
            raise ValueError("10 ms targets do not span this reference exactly")
        com = a["com_m"][idx]
        dense = (
            a["points_m"][idx],
            a["velocity_mps"][idx],
            com,
            np.deg2rad(a["lumbar_rotation_vector_deg"][idx]),
            np.maximum.accumulate(com[0, 2] - com[:, 2]),
        )
    return Reference(
        row,
        q[t],
        v[t],
        acc,
        stand,
        condition,
        feet,
        relative(d),
        a["points_m"][t],
        a["velocity_mps"][t],
        a["com_m"][t],
        np.deg2rad(a["lumbar_rotation_vector_deg"][t]),
        limits,
        np.maximum.accumulate(q[0, 2] - q[:, 2])[t],
        dense,
    )
