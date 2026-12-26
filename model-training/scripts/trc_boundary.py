"""Stop at the first state outside the source domain; never evaluate extrapolated muscle forces."""

import sys
from pathlib import Path

import opensim as os
from native_report import save
from trc_dynamic import Spine, run
from trc_reduced import Knee
from trc_rig import FRAMES, Rig


def boundary(spine, d):
    for c, x in zip(spine.cs, d.qpos[spine.qidx], strict=True):
        if not c.getRangeMin() <= x <= c.getRangeMax():
            return c.getName(), x, c.getRangeMin(), c.getRangeMax()
    return "", 0.0, 0.0, 0.0


def trial(r, folder, mode):
    for _, bank in r.extra.banks:
        bank.clean_state = os.State(bank.state)
    r.read(FRAMES[0])
    spine = Spine(r)
    original = r.m.eq_data.copy()
    for f in FRAMES:
        r.m.eq_data[:] = original
        for row in run(r, spine, folder, f, 1, 500, integrator=Knee(r, mode)):
            name, x, lo, hi = boundary(spine, r.d)
            if name or row["outside"] or row["tick"] == 500:
                yield {
                    "frame": f,
                    "end_ms": row["tick"],
                    "donor_axis": name,
                    "angle": x,
                    "low": lo,
                    "high": hi,
                    "model_axes": row["axes"],
                    "root_mm": row["root_mm"],
                    "curve_deg": row["curve_deg"],
                    "support_N": row["support_N"],
                    "terminated": bool(name or row["outside"]),
                }
                break


if __name__ == "__main__":
    folder, lib, source, path, dest = map(Path, sys.argv[1:6])
    mode = sys.argv[6]
    rows = []
    for row in trial(Rig(folder, lib, source, thumb=True), path, mode):
        rows.append(row)
        save(dest, "boundary_" + mode, rows)
