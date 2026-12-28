"""Publish a separate, cumulative motion index. Do not mutate a historical student's data."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from motionlab.data.artifacts import store, write_csv
from motionlab.data.cohort import training, labels
from motionlab.data.student_data import ledger, check_index
from .catalog import DONOR_STATES, verify, model_for, stored_motion


def sampling_weights(names):
    """Half of the draws start from a uniform body, half from a uniform heel separation."""
    cells = [s.split("-", 1) for s in names]
    widths = Counter(w for w, b in cells)
    bodies = Counter(b for w, b in cells)
    if not cells or len(names) != len(set(names)):
        raise ValueError("One distinct training reference per condition required")
    return {
        name: 0.5 / (len(bodies) * bodies[b]) + 0.5 / (len(widths) * widths[w])
        for name, (w, b) in zip(names, cells, strict=True)
    }


def build_inventory(root):
    idx = ledger()
    with (root / "audit.csv").open() as f:
        records = list(csv.DictReader(f))
    with (root / "geometry.csv").open() as f:
        kinematics = {r["case"]: r for r in csv.DictReader(f)}
    by_name = {row["case"]: row for row in records}
    original = {r["case"] for r in idx["conditions"]}
    if len(records) != len(original) or set(by_name) != original:
        raise ValueError("Incomplete original trajectory audit")
    for item in idx["conditions"]:
        row = by_name[item["case"]]
        if row["original_success"] != "1" or row["states"] != item.get(
            "states", DONOR_STATES
        ):
            raise ValueError("Historical states changed")
        if item["kind"] == "muscle" and row["commands"] != item["sha256"]:
            raise ValueError("Historical commands changed")
        if kinematics[item["case"]]["states"] != row["states"]:
            raise ValueError("Kinematics and replay refer to different states")
    paths = json.loads((root / "inputs/paths.json").read_text())
    if set(paths) != original:
        raise ValueError("Mixed or missing source files")
    allowed = set(labels(training(original, 512))) - original
    attempts = []
    for receipt in sorted((root / "supplement").glob("*/admission.json")):
        folder = receipt.parent
        info = json.loads(receipt.read_text())
        name = info["case"]
        if name not in allowed or folder.name != name:
            raise ValueError(f"Outside the train split: {name}")
        accepted = bool(info["admitted"])
        if accepted:
            path = folder / "serial.npz"
            candidate = verify(name, path)
            if not candidate["native_success"] or not candidate["original_success"]:
                raise ValueError(f"Cannot reproduce {name}")
            shape = tuple(map(float, name.split("-")[1:]))
            kinematics[name] = stored_motion(model_for(shape), path)
            idx["conditions"].append(
                dict(
                    case=name,
                    kind="muscle",
                    folder=f"supplement/{name}",
                    sha256=candidate["commands"],
                    states=candidate["states"],
                )
            )
            paths[name] = str(path)
            records.append(candidate)
        attempts.append(
            dict(
                case=name,
                accepted=int(accepted),
                reason=info["first_failure"],
                movement_ticks=info["duration"],
                peak_mm=info["physical_prefix_peak_mm"],
                return_mm=info["end_z_mm"],
                knee_error_deg=info["knee_return_deg"],
                bottom_tick=info["bottom_tick"],
                steps_2ms=5 * info["training_steps"],
                seconds=info["seconds"],
            )
        )
    check_index(idx)
    weights = sampling_weights([r["case"] for r in records])
    for row in records:
        for k in ("com_mm", "feet_mm", "angles_deg", "metrics", "loads"):
            row[k] = kinematics[row["case"]][k]
        row["source"] = (
            "supplement"
            if row["case"] not in original
            else ("cloud" if "/restored/" in paths[row["case"]] else "local")
        )
        row["proposed_weight"] = weights[row["case"]]
    return idx, paths, records, attempts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    idx, paths, records, attempts = build_inventory(args.root)
    if not attempts:
        raise ValueError("Run supplementary searches first")
    target = args.root / "inputs"
    store(target / "trajectories.json", idx)
    store(target / "merged_paths.json", paths)
    write_csv(args.root / "demonstrations.csv", records)
    write_csv(args.root / "supplement.csv", attempts)
    print(
        "Recorded",
        len(records),
        "of which native replays passed",
        sum(int(r["native_success"]) for r in records),
    )
    print(
        "Proposed 270/350 mm share",
        sum(
            r["proposed_weight"]
            for r in records
            if r["case"].split("-")[0] in ("270", "350")
        ),
    )


if __name__ == "__main__":
    main()
