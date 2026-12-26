"""Simultaneous hand, upper back and free rod probe. No force prescribed on the bar."""

import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
import opensim as os
from native_report import save
from squat_clock import SquatClock
from trc_grasp import hand
from trc_ranges import violations
from trc_rig import FRAMES
from trc_session import Probe
from trc_touch import Rig, Shaft, close, scan


class Posed(Shaft):
    target_pose = None

    def place(self, m, d, q):
        if self.target_pose is None:
            return super().place(m, d, q)
        self.geom = m.geom("bar_load").id
        self.floor = m.geom("floor").id
        self.history = []
        d.qpos[-7:] = self.target_pose
        self.start = d.qpos[-7:-4].copy()
        mj.mj_forward(m, d)

    def human_force(self, m, d, h):
        force = super().human_force(m, d, h)
        self.regions = set()
        self.vertical = {"back": 0.0, "r": 0.0, "l": 0.0}
        for i, c in enumerate(d.contact):
            if self.geom not in c.geom or c.efc_address < 0:
                continue
            v = np.empty(6)
            mj.mj_contactForce(m, d, i, v)
            if v[0] > 0:
                g = c.geom1 if self.geom == c.geom2 else c.geom2
                region = hand(m, g) or m.body(m.geom_bodyid[g]).name
                region = "back" if region.startswith("scapula_") else region
                self.regions.add(region)
                self.vertical[region] = self.vertical.get(region, 0.0) + (
                    1 if self.geom == c.geom2 else -1
                ) * (v[:3] @ c.frame.reshape(3, 3)[:, 2])
        if abs(sum(self.vertical.values()) + force[2]) > 1e-7:
            raise ValueError("partition")
        return force

    def after(self, m, d, h):
        super().after(m, d, h)
        self.history[-1]["regions"] = self.regions
        self.history[-1]["vertical"] = self.vertical


def capture(r, root, poses, interior=None):
    m, d = r.m, r.d
    starts = {}

    def check(r, f, deg, level, center, R, sides):
        if interior:
            interior.solve(r, f, deg, level, center, R)
        cursor = close(r, f, deg, level, center, R, sides)
        first = next(cursor)
        q = d.qpos.copy()
        data = [first, *cursor]
        if len(data) != 10 or not all(z["reached"] for z in data):
            raise ValueError("digits")
        starts[f, deg, level] = q

    list(scan(r, root, poses, check))
    if len(starts) != 35:
        raise ValueError("coverage")
    for (f, deg, level), q in starts.items():
        d.qpos[:] = q
        mj.mj_forward(m, d)
        gaps = {}
        for c in d.contact:
            if r.equipment.geom not in c.geom:
                continue
            g = c.geom1 if c.geom2 == r.equipment.geom else c.geom2
            key = hand(m, g) or m.body(m.geom_bodyid[g]).name
            gaps[key] = min(gaps.get(key, np.inf), 1000 * c.dist)
        yield (
            {
                "frame": f,
                "chart": deg,
                "level": level,
                "axes": " ".join(z[0] for z in violations(m, q)),
                "parts": " ".join(sorted(gaps)),
                "min_gap_mm": min(gaps.values(), default=None),
                "max_margin_mm": max(
                    (
                        1000 * c.includemargin
                        for c in d.contact
                        if r.equipment.geom in c.geom
                    ),
                    default=0,
                ),
            },
            q,
        )


def dynamic(r, tmp, root, starts, windows, traces=None, recruit=False):
    p = Probe(r, tmp)
    for row, q in starts:
        if row["axes"] or (row["min_gap_mm"] is not None and row["min_gap_mm"] < -1e-6):
            continue
        f = row["frame"]
        name = f"dev01_{FRAMES.index(f) + 1}.npz"
        with np.load(root / name) as z:
            if z["allow_training"] or z["frames"].tolist() != [f]:
                raise ValueError("identity")
            act = z["act"]
        r.m.eq_data[:] = p.orig
        for _, bank in r.extra.banks:
            bank.state = os.State(bank.clean_state)
        r.read(f)
        gear = r.equipment
        gear.target_pose = q[-7:]
        r.forward(q[:-7])
        force = r.force(act, lambda u: p.spine.start(r.d, u))
        audit = {}
        if recruit:
            from trc_recruit import redistribute

            act, force, audit = redistribute(r, act, force)
            print(audit, flush=True)
        np.savez_compressed(
            tmp / name,
            allow_training=False,
            qpos=q[None, :-7],
            frames=[f],
            act=act,
            forces=force,
        )
        p.clock = SquatClock(r.folder)
        p.reset(f, windows)
        np.testing.assert_allclose(r.d.qpos, q, atol=1e-9, rtol=0)
        for _ in range(windows):
            _, stop, end, info = p.step(act)
            if stop or end:
                break
        h = gear.history
        if not h:
            raise ValueError("no samples")
        if traces is not None:
            for t, z in enumerate(h, 1):
                traces.append(
                    {
                        "frame": f,
                        "chart": row["chart"],
                        "tick": t,
                        "bar_mm": z["bar_mm"],
                        "overlap_mm": z["depth_mm"],
                        "together": {"l", "r", "back"} <= z["regions"],
                        **z["vertical"],
                    }
                )
        axes = info["reason"].split()
        margins = [
            min(abs(q[r.m.joint(n).qposadr[0]] - r.m.joint(n).range))
            for n in axes
            if n in r.idx or n in r.ex.curves
        ]
        result = {
            **audit,
            "min_initial_axis_margin_rad": min(margins, default=None),
            "frame": f,
            "chart": row["chart"],
            "level": row["level"],
            "mass": gear.mass,
            "ticks": len(h),
            "left": sum("l" in z["regions"] for z in h),
            "right": sum("r" in z["regions"] for z in h),
            "back": sum("back" in z["regions"] for z in h),
            "together": sum({"l", "r", "back"} <= z["regions"] for z in h),
            "other": " ".join(
                sorted(set.union(*(z["regions"] for z in h)) - {"l", "r", "back"})
            ),
            "peak_depth_mm": max(z["depth_mm"] for z in h),
            "remote_mm": max(z["remote_mm"] for z in h),
            "bar_mm": h[-1]["bar_mm"],
            "error_Ns": max(z["error_Ns"] for z in h),
            "terminal": stop,
            "truncated": end,
            "reason": info["reason"],
        }
        print(result, flush=True)
        yield result


if __name__ == "__main__":
    folder, lib, source, root, poses, dest = map(Path, sys.argv[1:7])
    mass, windows = map(int, sys.argv[7:9])
    with poses.open() as fp:
        records = list(csv.DictReader(fp))
    r = Rig(folder, lib, source, thumb=True, equipment=Posed(mass))
    from trc_interior import Interior

    interior = Interior(r) if "--interior" in sys.argv else None
    starts = list(capture(r, root, records, interior))
    if interior:
        save(dest, "interior_" + str(mass), interior.audit)
    save(dest, "combined_start_" + str(mass), [row for row, q in starts])
    if (
        len(starts) != 35
        or not interior
        and any(
            row["axes"] or (row["min_gap_mm"] is not None and row["min_gap_mm"] < -1e-6)
            for row, q in starts
        )
    ):
        raise ValueError("bad starts")
    extend = "--extend" in sys.argv
    if "--recruit" in sys.argv and not extend:
        raise ValueError("recruit requires extended grid")
    if extend:
        starts = [
            (row, q)
            for row, q in starts
            if row["level"] == 4 and row["chart"] in (30, 60)
        ]
        if not interior or len(starts) != 10:
            raise ValueError("extension grid")
    else:
        with TemporaryDirectory() as tmp:
            save(
                dest,
                "combined_" + str(mass),
                list(dynamic(r, Path(tmp), root, starts, windows)),
            )

    # Counterfactual: the geometric surface alone can transmit compressive forces.
    # Change only the hands. Never silently replace the published model.
    for g in range(r.m.ngeom):
        if hand(r.m, g):
            r.m.geom_margin[g] = 0
            r.m.geom_gap[g] = 0
    if "--flight" in sys.argv:
        if not extend:
            raise ValueError("flight requires extension grid")
        # Paired negative control: the shaft is present but cannot push the body.
        r.m.geom_conaffinity[r.m.geom("bar_load").id] = 0
    traces = [] if extend else None
    with TemporaryDirectory() as tmp:
        save(
            dest,
            "surface_" + str(mass),
            list(
                dynamic(
                    r, Path(tmp), root, starts, windows, traces, "--recruit" in sys.argv
                )
            ),
        )

    if "--flight" in sys.argv:
        for z in traces:
            n = z["tick"]
            if (
                any(z[k] != 0 for k in ("l", "r", "back", "overlap_mm"))
                or abs(z["bar_mm"] + 9.81 * 0.0005**2 * n * (n + 1) * 500) > 1e-6
            ):
                raise ValueError("flight control")
    if extend:
        save(dest, "traces_" + str(mass), traces)
