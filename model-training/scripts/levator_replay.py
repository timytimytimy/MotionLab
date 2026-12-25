"""Activate the two named levators in an isolated 438-channel native replay."""

import sys
from pathlib import Path

import numpy as np
from joint_start import solve
from knee_native import probe
from loaded_start import align
from native_report import save


class Candidate:
    load_start = staticmethod(align)

    def __init__(self, enabled):
        self.include_levator = enabled
        self.samples = []
        self.pose = []

    def __call__(self, A, lo, hi, target, names, axes, lengths):
        self.labels = names
        indices = [i for i, n in enumerate(axes) if "clavicular" in n]
        assert len(indices) == 10
        self.bound = solve(A[indices], lo, hi, target[indices])[3]
        self.geometry = (A, lo, hi, target)
        if self.include_levator:
            if names[-2:] != ["probe_LevatorScapulae_r", "probe_LevatorScapulae_l"]:
                raise ValueError("order")
            self.low = lo[-2:]
            self.high = hi[-2:]

    def observe(self, m, d, t):
        self.pose.append([d.joint("acromioclavicular_r1_" + s).qpos[0] for s in "rl"])

    def force_observer(self, drive, force, R):
        if self.include_levator:
            self.samples.append(force[-2:].copy())
            self.recruit = drive.activation[-2:]


def run(folder, lib, ms, deg):
    old = Candidate(False)
    new = Candidate(True)
    rows = []
    for obj in (old, new):
        r, q = probe(folder, lib, ms, deg, True, True, equilibrium="static", audit=obj)
        if obj is old:
            start = q[0]
        else:
            np.testing.assert_array_equal(q[0], start)
            np.testing.assert_array_equal(old.labels, new.labels[:436])
            for i, (a, b) in enumerate(zip(old.geometry, new.geometry, strict=True)):
                np.testing.assert_allclose(
                    a, b if i == 3 else b[..., :436], atol=1e-8, rtol=0
                )
        for j, s in enumerate("rl"):
            row = {
                **r,
                "side": s,
                "girdle_bound": obj.bound,
                "ac_end_deg": np.degrees(obj.pose[-1][j]),
            }
            for k in ("lo_N", "hi_N", "activation", "start_N", "end_N", "max_N"):
                row[k] = ""
            if obj is new:
                F = np.stack(obj.samples)[:, j]
                if len(F) != round(100 / ms) + 1:
                    raise ValueError("trace")
                row.update(
                    lo_N=obj.low[j],
                    hi_N=obj.high[j],
                    activation=obj.recruit[j],
                    start_N=F[0],
                    end_N=F[-1],
                    max_N=max(F),
                )
            rows.append(row)
    for j in range(2):
        change = np.degrees(np.array(new.pose)[:, j] - np.array(old.pose)[:, j])
        rows[j]["peak_change_deg"] = 0
        rows[2 + j]["peak_change_deg"] = max(abs(change))
    return rows


if __name__ == "__main__":
    folder, lib, out, ms, deg = sys.argv[1:]
    save(
        Path(out),
        "levator_" + deg + "_" + ms,
        run(Path(folder), lib, float(ms), int(deg)),
    )
