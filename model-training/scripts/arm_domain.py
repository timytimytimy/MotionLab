"""Shared source range and explicit AC/SC replay, pure kinematic probes."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_variant import AC, SC
from exact_joints import Exact
from joint_audit import limits
from joint_source import armature, couple, error, host, local, transform
from mechanics import ARM
from moving_routes import Routes
from native_report import save

NAMES = "DELT1 DELT2 DELT3 BIClong TMAJ CORB PECM1 LAT1 LAT3 PQ".split()


class Pair:
    def __init__(self, folder, free, *, biceps_skip=()):
        self.ex = ex = Exact(
            folder, free_shoulders="chart" if free else False, biceps_skip=biceps_skip
        )
        self.m = m = ex.m
        self.d = mj.MjData(m)
        self.r = Routes(m, folder / "mob7.osim", NAMES)
        self.o, self.s = armature(folder, "arm")
        self.free = free
        self.keys = list(ARM) + list(SC + AC if free else ())
        self.muscles = [self.o.getMuscles().get(n) for n in NAMES]
        self.coords = [
            self.o.getCoordinateSet().get("elbow_flexion" if n == "elbow_flex" else n)
            for n in self.keys
        ]
        dom, _ = limits(m, folder)
        self.bounds = []
        for n, c in zip(self.keys, self.coords):
            lr = [dom[m.joint(n + "_" + side).id][0] for side in "rl"]
            a = max(c.getRangeMin(), *[r[0] for r in lr])
            b = min(c.getRangeMax(), *[r[1] for r in lr])
            if not a < b:
                raise ValueError(n)
            self.bounds.append([a, b])
        self.ids = [[m.actuator(n + s).id for n in NAMES] for s in ("", "_left")]

    def source(self, q):
        o, s = self.o, self.s
        for c, x in zip(self.coords, q, strict=True):
            c.setValue(s, x, False)
        couple(o, s)
        if self.free:
            for c, x in zip(self.coords[len(ARM) :], q[len(ARM) :], strict=True):
                c.setValue(s, x, False)
            o.realizePosition(s)
        if max(abs(c.getValue(s) - x) for c, x in zip(self.coords, q)) > 1e-10:
            raise ValueError("chart")
        return np.array([a.getLength(s) for a in self.muscles])

    def sample(self, q, check=False):
        d, m = self.d, self.m
        self.ex.forward(d, {k + "_" + s: v for s in "rl" for k, v in zip(self.keys, q)})
        src = self.source(q)
        live = d.actuator_length[self.ids].copy()
        chords = np.array(
            [[self.r.geometry(m, d, i)[0] for i in ids] for ids in self.ids]
        )
        # Body rollout uses moving chords for DELT2 only.
        live[:, 1] = chords[:, 1]
        gaps = []
        if check:
            for side in "rl":
                S = np.diag([1, 1, -1 if side == "l" else 1])
                for b in ("clavicle", "scapula", "humerus", "ulna", "radius", "hand"):
                    x, R = transform(self.o.getBodySet().get(b), self.s)
                    name = ("capitate" if b == "hand" else b) + "_" + side
                    gaps.append(
                        error(
                            local(host(d, "thorax"), host(d, name)), (S @ x, S @ R @ S)
                        )
                    )
        return np.array([live[0], live[1], chords[0], chords[1], src]), gaps


def series(p, N):
    rng = np.random.default_rng(2701)
    lo, hi = np.array(p.bounds).T

    for i in range(N):
        # Same primary draws in both models
        q = np.random.default_rng(2710 + i).uniform(lo[:7], hi[:7], (2, 7))
        q = np.hstack((q, rng.uniform(lo[7:], hi[7:], (2, len(lo) - 7))))
        path = np.linspace(*q, 65)
        yield path


def sweep(p, N=16):
    values, paths, gaps, backward = [], [], [], []
    for path in series(p, N):
        paths.append(path)
        v = []
        for k, x in enumerate(path):
            y, g = p.sample(x, k % 16 == 0)
            v.append(y)
            gaps.extend(g)
        values.append(v)
        backward.append([p.source(x) for x in path[::-1]][::-1])
    v = np.array(values)
    paths = np.array(paths)
    rev = np.array(backward)
    for i, name in enumerate(NAMES):
        for j, key in enumerate(["live_r", "live_l", "chord_r", "chord_l", "donor"]):
            line, cell = np.unravel_index(
                np.nanargmax(abs(np.diff(v[:, :, j, i], axis=1))), (N, 64)
            )
            x, y = paths[line, cell : cell + 2]
            a, b = v[line, cell : cell + 2, j, i]
            row = dict(
                name=name,
                mode=key,
                line=line,
                cell=cell,
                max_step_mm=1000 * abs(b - a),
                nonfinite=int((~np.isfinite(v[:, :, j, i])).sum()),
                donor_nonfinite=int((~np.isfinite(v[:, :, 4, i])).sum()),
                mae_finite_mm=1000 * np.nanmean(abs(v[:, :, j, i] - v[:, :, 4, i])),
                reverse_failed=int(
                    (np.isfinite(rev[:, :, i]) != np.isfinite(v[:, :, 4, i])).sum()
                ),
                reverse_mm=1000 * np.nanmax(abs(rev[:, :, i] - v[:, :, 4, i])),
                frame_mm=max(g[0] for g in gaps),
                frame_deg=max(g[1] for g in gaps),
            )
            row.update(mm7=None, mm14=None, mm21=None, invalid_refine=0)
            for k in range(1, 22):
                mid = (x + y) / 2
                c = p.sample(mid)[0][j, i]
                if not np.isfinite(c):
                    row["invalid_refine"] = 1
                    break
                if abs(a - c) > abs(c - b):
                    b, y = c, mid
                else:
                    a, x = c, mid
                if k in (7, 14, 21):
                    row["mm" + str(k)] = 1000 * abs(a - b)
            yield row


if __name__ == "__main__":
    dst = Path(sys.argv[2])
    free = "--free" in sys.argv
    save(dst, "free" if free else "linked", list(sweep(Pair(Path(sys.argv[1]), free))))
