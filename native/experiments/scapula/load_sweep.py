"""Experiment 03. Compare two prescribed scapular paths under equal loads."""

import argparse
import json
import subprocess
from pathlib import Path

from compensation import HERE, fit, new_model, osIM, upstream
from recruitment import conic, prepare, replay
from run import save

MASSES = [16, 24, 32, 40, 45, 48, 50, 55, 60, 80]


def tracks(root):
    source = json.loads(subprocess.check_output(["node", str(HERE / "tracks.mjs")]))
    selected = [f for f in source if f["cap"] in (0, 10)]
    poses = list(fit(new_model(root), selected))
    for f, p in zip(selected, poses, strict=True):
        p.cap = f["cap"]
    return poses


def sweep(root, out):
    rmr, _ = upstream(root)
    osIM.Logger.setLevelString("error")
    poses = tracks(root)
    rows = []
    bundles = []
    for kg in MASSES:
        for lateral in (0, 0.2):
            for frame in prepare(new_model(root), rmr, poses, kg, lateral):
                for cone in [True] if lateral else [True, False]:
                    case = "outward" if lateral else "vertical" if cone else "no_cone"
                    pose = frame.pose
                    key = {"kg": kg, "cap": pose.cap, "phase": pose.phase}
                    minimum = conic(frame, cone=cone, demand=True)
                    if abs(minimum - 1) < 1e-5:
                        raise RuntimeError("Capacity boundary unresolved")
                    valid = minimum < 1
                    x = conic(frame, cone=cone, assisted=not valid)
                    diagnostic = replay(frame, x, cone)
                    names = frame.engine.muscleNames
                    pm = names.index("PectoralisMinor")
                    row = dict(
                        **key,
                        case=case,
                        retract=pose.retract,
                        min_ceiling=minimum,
                        feasible=int(valid),
                        reserve_Nm=diagnostic.pop("reserve_Nm"),
                        **{k: v if valid else "" for k, v in diagnostic.items()},
                        peak_activation=max(x[:33]) if valid else "",
                        minor_active_N=x[pm] * frame.active[pm] if valid else "",
                    )
                    rows.append(row)
                    if case == "vertical" and valid:
                        b = key.copy()
                        for name, a, active, passive in zip(
                            names, x[:33], frame.active, frame.passive, strict=True
                        ):
                            b[name + "_a"] = a
                            b[name + "_active_N"] = a * active
                            b[name + "_passive_N"] = passive
                        bundles.append(b)
        print(kg, len(rows), flush=True)
    out.mkdir(exist_ok=True, parents=True)
    save(out / "sweep.csv", rows)
    save(out / "sweep_bundles.csv", bundles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rmr-root", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    sweep(args.rmr_root.resolve(), args.out)
