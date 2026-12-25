"""Static allocation changes muscle recruitment only. No force or pose injection."""

import sys
from pathlib import Path

import numpy as np
from contact_ports import Ports
from knee_native import probe
from knee_support import Audit
from native_report import save
from support_cone import solve


class Trial(Audit):
    def __init__(self, mode):
        self.mode = mode
        self.samples = []
        self.centers = []

    def support(self, d, *args):
        super().support(d, *args)
        m = d.model
        self.floor = m.geom("floor").id
        self.sides = np.array(
            [
                m.body(max(m.geom_bodyid[c.geom])).name[-1]
                for c in d.contact
                if self.floor in c.geom
            ]
        )
        if set(self.sides) != {"r", "l"}:
            raise ValueError("sides")
        self.contacts = len(self.sides)
        self.offset = d.qpos[2]

    def __call__(self, A, lo, hi, target, names, axes, lengths):
        rhs = self.gravity - self.passive
        self.legs = [
            i
            for i, n in enumerate(axes)
            if n.startswith(("hip_", "knee_", "ankle_", "subtalar_", "mtp_"))
        ]
        if len(self.legs) != 14:
            raise ValueError("legs")
        keep = np.r_[np.arange(6), 6 + np.array(self.legs)]
        B = np.vstack([np.zeros((6, 436)), A[self.legs]])
        if self.mode == "fixed":
            F = np.column_stack([self.x, np.zeros((self.contacts, 2))])
        else:
            goals = {
                "midpoint": ["shear", "reserve"],
                "shear": ["shear"],
                "reserve": ["reserve"],
            }[self.mode]
            F = np.mean(
                [
                    solve(
                        self.frames[keep], self.mu, B * (hi - lo), rhs[keep] - B @ lo, k
                    )[0]
                    for k in goals
                ],
                axis=0,
            )
        self.project = rhs - self.frames @ F.ravel()
        np.testing.assert_allclose(self.project[:6], 0, atol=1e-5)
        self.predicted = np.array([F[self.sides == s].sum(0)[[1, 2, 0]] for s in "rl"])

    def reallocate(self, target):
        new = self.project[6:]
        other = np.delete(new - target, self.legs)
        np.testing.assert_allclose(other, 0, atol=1e-8)
        return new if self.mode != "fixed" else target

    def observe(self, m, d, t):
        if not self.samples:
            self.ports = Ports(
                m,
                {
                    s: (
                        [
                            i
                            for i, b in enumerate(m.geom_bodyid)
                            if m.body(b).name in ("calcn_" + s, "toes_" + s)
                        ],
                        [self.floor],
                    )
                    for s in "rl"
                },
            )
            self.delta_mm = 1000 * (d.qpos[2] - self.offset)
            self.initial = sum(
                self.floor in c.geom and c.efc_address >= 0 for c in d.contact
            )
        self.ports.observe(d)
        self.samples.append(self.ports.last[:, :3].copy())
        self.centers.append([d.body("calcn_" + s).xpos.copy() for s in "rl"])

    def report(self, stats):
        f = np.stack(self.samples)
        feet = np.stack(self.centers)
        h = stats["ms"]
        if len(f) != round(100 / h):
            raise ValueError("duration")
        for j, s in enumerate("rl"):
            for start, end in [(0, 10), (10, 100), (90, 100)]:
                w = f[round(start / h) : round(end / h), j]
                mean = w.mean(0)
                p = self.predicted[j]
                yield {
                    "mode": self.mode,
                    "ms": h,
                    "side": s,
                    "from_ms": start,
                    "to_ms": end,
                    "target_x": p[0],
                    "target_y": p[1],
                    "target_z": p[2],
                    "actual_x": mean[0],
                    "actual_y": mean[1],
                    "actual_z": mean[2],
                    "min_z": min(w[:, 2]),
                    "shear_error": np.linalg.norm(mean[:2] - p[:2]),
                    "calcaneus_travel_mm": 1000
                    * np.linalg.norm(
                        feet[: round(end / h), j, :2] - feet[0, j, :2], axis=1
                    ).max(),
                    "candidate_contacts": self.contacts,
                    "initial_contacts": self.initial,
                    "start_z_shift_mm": self.delta_mm,
                    "z_end_mm": stats["end_z_mm"],
                    "knee_end_deg": stats["final_deg"],
                    "static_residual": stats["norm"],
                }


def run(folder, lib, mode, ms):
    audit = Trial(mode)
    stats, _ = probe(folder, lib, ms, 90, True, True, equilibrium="static", audit=audit)
    return list(audit.report(stats))


if __name__ == "__main__":
    folder, lib, out, mode, ms = sys.argv[1:]
    save(
        Path(out),
        "transfer_" + mode + "_" + ms,
        run(Path(folder), lib, mode, float(ms)),
    )
