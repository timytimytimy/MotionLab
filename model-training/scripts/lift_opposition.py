"""Axial thumb alignment is separate from a count of contacts."""

import sys
from pathlib import Path

import numpy as np
from lift_capacity import prepare, recruit, static
from lift_palm import check, palm
from lift_probe import reset
from lift_receipt import summarize
from lift_transfer import trial
from lift_wrist import setup
from native_report import save
from trc_points import pads
from upper_common import limits


def measure(r, tag):
    d = r.d
    axis = d.geom("bar_load").xmat.reshape(3, 3)[:, 2]
    sites = list(pads(r))
    for row in check(r, tag):
        s = row["side"]
        thumb = [c for c in sites if c[1] == "distal_thumb_" + s]
        index = [c for c in sites if c[1] == "2distph_" + s]
        dist, a, b = min(
            ((abs((a[2] - b[2]) @ axis), a, b) for a in thumb for b in index),
            key=lambda t: t[0],
        )
        normal = np.degrees(np.arccos(np.clip(a[3] @ b[3], -1, 1)))
        yield {
            "variant": tag,
            "side": s,
            "wrist_deg": row["wrist_source_deg"],
            "tip_offset_mm": 1000 * dist,
            "normal_angle_deg": normal,
            "rib_mm": row["rib_mm"],
            "hits": row["hits"],
            "patches": row["patches"],
        }


def main(folder, lib, source, out):
    r, sp = setup(folder, lib, source, 20)
    eq = r.m.eq_data.copy()
    bounds = limits(folder)
    with np.load(out / "wrist.npz", allow_pickle=False) as z:
        if z["allow_training"].item() is not False:
            raise ValueError("archive")
        poses = {k: z[k] for k in z.files if k != "allow_training"}
    rows = []
    records = []
    extra = {}
    for tag, q in poses.items():
        reset(r, "bench", q, palms=True)
        rows.extend(measure(r, tag))
    for base in ("index0", "index-10"):
        tag = "approach_" + base
        r.m.eq_data[:] = eq
        reset(r, "bench", poses[base], palms=True)
        for side in "rl":
            if not palm(
                r,
                side,
                ["firstmc", "fifthmc", "2proxph"],
                single_tip=True,
                bounds=bounds,
                approach=True,
            ):
                raise ValueError("tip approach")
        qi = r.d.qpos.copy()
        extra[tag] = qi
        fn = prepare(r, sp, "bench", qi, palms=True)
        rows.extend(measure(r, tag))
        gap = static(r, "bench", 20)[0]
        act, force, err, _ = recruit(r, fn, "bench", 20)
        for h in (0.00025, 0.000125):
            r.m.eq_data[:] = eq
            data = trial(r, sp, "bench", qi, h, act, force, palms=True)
            rec = {
                **summarize(data, 20),
                "variant": tag,
                "strict_inner_Nm": gap,
                "fit_Nm": err,
            }
            records.append(rec)
            print(tag, h, rec["valid_ms"], rec["axes"], rec["peak_human_N"], flush=True)
            save(out, "opposition", rows)
            save(out, "approach", records)
    np.savez_compressed(out / "approach.npz", allow_training=False, **extra)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
