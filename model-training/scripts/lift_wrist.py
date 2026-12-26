"""Reposition both hands with the original 428-channel physics. No pose tracking."""

import sys
from pathlib import Path

import numpy as np
import opensim as os
from lift_capacity import prepare, recruit
from lift_palm import check, palm
from lift_probe import reset
from lift_receipt import summarize
from lift_station import Station
from lift_transfer import trial
from native_report import save
from trc_dynamic import Spine
from trc_fixture import surface
from trc_rig import Rig
from upper_common import limits


def setup(folder, lib, source, kg, *, station=Station):
    r = Rig(folder, lib, source, thumb=True, equipment=station(kg))
    surface(r)
    r.read(240)
    sp = Spine(r)
    for _, bank in r.extra.banks:
        bank.clean_state = os.State(bank.state)
    return r, sp


def generate(r, root, out):
    with np.load(root / "palm.npz", allow_pickle=False) as z:
        if z["allow_training"].item() is not False:
            raise ValueError("archive")
        init = z["bilateral_palm"]
    bounds = limits(r.folder)
    poses = {"baseline": init}
    for angle in (0, -10, -25, 10):
        for index in (False, True):
            if index and angle not in (0, -10):
                continue
            tag = ("index" if index else "wrist") + str(angle)
            base = poses["wrist" + str(angle)] if index else init
            reset(r, "bench", base, palms=True)
            targets = ["firstmc", "fifthmc"] + ["2proxph"] * int(index)
            for side in "rl":
                if not palm(
                    r, side, targets, wrist_deg=angle, single_tip=index, bounds=bounds
                ):
                    raise ValueError(("fit", tag, side))
            poses[tag] = r.d.qpos.copy()
            reset(r, "bench", poses[tag], palms=True)
            list(check(r, tag))
    np.savez_compressed(out / "wrist.npz", allow_training=False, **poses)
    return poses


def main(folder, lib, source, root, out):
    records = []
    traces = []
    for kg in (20, 5):
        r, sp = setup(folder, lib, source, kg)
        eq = r.m.eq_data.copy()
        if kg == 20:
            poses = generate(r, root, out)
        for tag in ("index0", "index-10", "wrist0", "wrist-10"):
            q = poses[tag]
            r.m.eq_data[:] = eq
            fn = prepare(r, sp, "bench", q, palms=True)
            act, force, res, err = recruit(r, fn, "bench", kg)
            if tag.startswith("index") and res > 1e-6:
                raise ValueError("index balance")
            for h in (0.0005, 0.00025, 0.000125):
                r.m.eq_data[:] = eq
                data = trial(r, sp, "bench", q, h, act, force, palms=True)
                for row in data:
                    row["variant"] = tag
                    row["plan_kg"] = kg
                rec = summarize(data, kg)
                rec.update(
                    max_joint_error_Nm=res,
                    max_force_error_N=err,
                    peak_activation=max(act),
                )
                print(
                    tag,
                    kg,
                    h,
                    rec["valid_ms"],
                    rec["axes"],
                    rec["peak_human_N"],
                    rec["last_height_delta_mm"],
                    flush=True,
                )
                records.append(rec)
                traces.extend(data)
                save(out, "rollouts", records)
                save(out, "steps", traces)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
