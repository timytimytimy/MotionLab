"""Third timestep cross-check of the 20 kg lift-off and bench contact cases."""

import sys
from pathlib import Path

import numpy as np
import opensim as os
from lift_capacity import prepare, recruit
from lift_receipt import summarize
from lift_station import Station
from lift_transfer import trial
from native_report import save
from trc_dynamic import Spine
from trc_fixture import surface
from trc_rig import Rig


def refine(r, sp, root, out):
    eq = r.m.eq_data.copy()
    rows = []
    traces = []
    for name, tags in (
        ("station", ("conventional", "sumo")),
        ("palm", ("bench_blades", "bilateral_palm")),
    ):
        with np.load(
            (root if name == "station" else out) / (name + ".npz"), allow_pickle=False
        ) as z:
            if z["allow_training"].item() is not False:
                raise ValueError("archive")
            for tag in tags:
                q = z[tag]
                patch = tag.endswith("palm")
                v = tag if name == "station" else "bench"
                for demand in (20, 40) if name == "station" else (20,):
                    r.m.eq_data[:] = eq
                    fn = prepare(r, sp, v, q, palms=patch)
                    act, force, _, _ = recruit(r, fn, v, demand)
                    trace = trial(r, sp, v, q, 0.000125, act, force, palms=patch)
                    for x in trace:
                        x["variant"] = tag
                        x["plan_kg"] = demand
                    rows.append(summarize(trace, demand))
                    print(
                        tag,
                        demand,
                        rows[-1]["valid_ms"],
                        rows[-1]["peak_gap_mm"],
                        flush=True,
                    )
                    traces.extend(trace)
                    save(out, "refine", rows)
                    save(out, "refine_transfer", traces)


if __name__ == "__main__":
    folder, lib, source, root, out = map(Path, sys.argv[1:])
    r = Rig(folder, lib, source, thumb=True, equipment=Station(20))
    surface(r)
    r.read(240)
    for _, bank in r.extra.banks:
        bank.clean_state = os.State(bank.state)
    refine(r, Spine(r), root, out)
