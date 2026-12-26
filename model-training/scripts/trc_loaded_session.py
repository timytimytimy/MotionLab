"""Private free-bar starts. Rebuild the shaft on every reset and every replay."""

import json
import sys
from pathlib import Path

import numpy as np
from native_report import save
from trc_fixture import build, surface
from trc_resume import FRAMES, Stepping


def shaft(data, frame, mass):
    v = data["shaft"].copy()
    if (
        data["allow_training"].item() is not False
        or data["frames"].tolist() != [frame]
        or data["mass"].item() != mass
        or v.shape != (7,)
        or not np.isfinite(v).all()
        or abs(np.linalg.norm(v[3:]) - 1) > 1e-10
    ):
        raise ValueError("private reset identity")
    return v


class Loaded(Stepping):
    def reset(self, f, windows):
        self.close()
        gear = self.r.equipment
        gear.target_pose = None
        with np.load(
            self.folder / f"dev01_{FRAMES.index(f) + 1}.npz", allow_pickle=False
        ) as z:
            gear.target_pose = shaft(z, f, gear.mass)
        x = super().reset(f, windows)
        if x.shape != (712,) or not np.array_equal(
            self.r.d.qpos[-7:], gear.target_pose
        ):
            self.close()
            raise ValueError("reset")
        return x


def verify(p, f):
    x = p.reset(f, 25)
    hold = x[-428:].copy()
    p.step(hold)
    snapshot = json.loads(json.dumps(p.checkpoint(), allow_nan=False))
    first = p.step(hold)
    p.restore(snapshot)
    second = p.step(hold)
    np.testing.assert_array_equal(first[0], second[0])
    if first[1:] != second[1:]:
        raise ValueError("contact history")
    start = None
    for i in range(3, 26):
        _, stop, end, info = p.step(hold)
        if i == 10:
            start = p.r.equipment.history[-1]["bar_mm"]
        if stop or end:
            break
    history = p.r.equipment.history
    if not start or len(history) < 200 or stop == end:
        raise ValueError("window")
    return {
        "frame": f,
        "kg": p.r.equipment.mass,
        "replay_20ms": True,
        "duration_ms": len(history) / 2,
        "bar_100_mm": start,
        "end_bar_mm": history[-1]["bar_mm"],
        "min_rear_N": min(z["min_rear_N"] for z in p.clock.rows),
        "max_foot_move_mm": max(z["max_move_mm"] for z in p.clock.rows),
        "together_ms": sum({"l", "r", "back"} <= z["regions"] for z in history) / 2,
        "end_together": {"l", "r", "back"} <= history[-1]["regions"],
        "max_overlap_mm": max(z["depth_mm"] for z in history),
        "remote_mm": max(z["remote_mm"] for z in history),
        "stop": stop,
        "truncated": end,
        "reason": info["reason"],
    }


if __name__ == "__main__":
    folder, lib, source, path, dest = map(Path, sys.argv[1:6])
    kg = int(sys.argv[6])
    rig = build(folder, lib, source, kg)
    surface(rig)
    p = Loaded(rig, path)
    results = []
    for f in FRAMES:
        row = verify(p, f)
        print(row, flush=True)
        results.append(row)
        save(dest, "session_" + str(kg), results)
