"""Read-only audit of archived demonstrations and new teacher candidates."""

import argparse
import csv
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from motionlab.body.anatomy import FEET, measurements
from motionlab.body.physics import mj
from motionlab.body.subjects import Shape, build
from motionlab.data.examples import admitted
from motionlab.data.student_data import ledger
from motionlab.evaluation.metrics import result
from motionlab.evaluation.validation import evaluate

DONOR_STATES = "d8da9cfeed9499fa7842b6feb954bb0de0aae9e881edb64a5512f98b40ec08fe"


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def identify(paths):
    rows = ledger()["conditions"]
    expected = {row.get("states", DONOR_STATES): row for row in rows}
    found = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            if "states" not in f:
                continue
            hash_ = digest(f["states"])
            if hash_ not in expected:
                continue
            row = expected[hash_]
            if row["kind"] == "muscle" and digest(f["u"]) != row["sha256"]:
                raise ValueError(f"Command mismatch for {row['case']}")
            found.setdefault(row["case"], path)
    if len(found) != len(rows):
        raise ValueError(f"Missing {sorted({r['case'] for r in rows}-found.keys())}")
    return found


@lru_cache(maxsize=1)
def model_for(shape):
    return build(Shape(*shape))


def stored_motion(m, path):
    """Read only kinematics. No simulation step or control command in this audit."""
    feet = [m.body(name).id for name in FEET]
    leg = [
        m.joint(name + "_" + s).qposadr[0]
        for s in "rl"
        for name in ("hip_flexion", "knee_angle", "ankle_angle")
    ]
    with np.load(path, allow_pickle=False) as f:
        x, h, joints, loads = f["states"], f["metrics"], f["joints"], f["loads"]
    d = mj.MjData(m)
    com = np.empty((len(x), 3))
    foot = np.empty((len(x), 4, 2))
    for i, q in enumerate(x[:, : m.nq]):
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        com[i] = d.subtree_com[1]
        foot[i] = d.xpos[feet, :2]
    z = 1000 * (com[0] - com[1:])
    slip = 1000 * np.linalg.norm(foot[1:] - foot[0], axis=2).max(1)
    errors = dict(
        com_mm=np.max(abs(z - h[:, :3])),
        feet_mm=np.max(abs(slip - h[:, 3])),
        angles_deg=np.max(abs(np.degrees(x[1:, leg]) - joints)),
    )
    if not all(np.isfinite(v) and v < 1e-7 for v in errors.values()):
        raise ValueError(f"Inconsistent recorded kinematics {path}: {errors}")
    # Support is a recorded measurement. Pin its identity, not just the state hash.
    return dict(**errors, states=digest(x), metrics=digest(h), loads=digest(loads))


def audit_motion(root):
    paths = json.loads((root / "inputs/paths.json").read_text())
    checks = []
    expected = {
        row["case"]: row.get("states", DONOR_STATES) for row in ledger()["conditions"]
    }
    if set(expected) != set(paths):
        raise ValueError("Need a complete motion set")
    for name, path in sorted(paths.items(), key=lambda p: p[0].split("-", 1)[1]):
        shape = tuple(map(float, name.split("-")[1:]))
        row = stored_motion(model_for(shape), path)
        if row["states"] != expected[name]:
            raise ValueError(f"Changed states: {name}")
        checks.append(dict(case=name, **row))
    with (root / "geometry.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(checks[0]))
        out.writeheader()
        out.writerows(checks)
    print(
        len(checks),
        "kinematic checks",
        {k: max(r[k] for r in checks) for k in ("com_mm", "feet_mm", "angles_deg")},
    )


def verify(case, path, *, replay=True):
    width, *shape = map(float, case.split("-"))
    m = model_for(tuple(shape))
    with np.load(path, allow_pickle=False) as f:
        run = dict(f)
    if len(run["metrics"]) != 461:
        raise ValueError(f"Wrong duration {case}")
    admitted(m, run, 400, 4)
    initial = run["states"][0]
    if abs(measurements(m, initial)[0] * 1000 - width) > 0.5:
        raise ValueError(f"Wrong stance {case}")
    r = result(m, run, 400)
    if replay:
        check = evaluate(
            dict(initial=initial, period=461), lambda d, x, i: run["u"][i], reps=1, m=m
        )
        s = result(m, check, 400)
    else:
        s = {}
    return dict(
        case=case,
        states=digest(run["states"]),
        commands=digest(run["u"]),
        original_success=r["success"],
        native_success=s.get("success", ""),
        native_reason=s.get("first_failure", ""),
        native_depth=s.get("physical_prefix_peak_mm", ""),
        original_depth=r["physical_prefix_peak_mm"],
        bottom_tick=r["bottom_tick"],
        hip_R_deg=float(run["joints"][int(r["bottom_tick"]) - 1, 0]),
        knee_R_deg=float(run["joints"][int(r["bottom_tick"]) - 1, 1]),
        ankle_R_deg=float(run["joints"][int(r["bottom_tick"]) - 1, 2]),
        engine=mj.__version__,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("restored", type=Path)
    p.add_argument("root", type=Path, help="Study output directory")
    p.add_argument("--original", type=Path, default=Path("runs/family"))
    p.add_argument(
        "--donor",
        type=Path,
        default=Path("runs/deep/body1-full/signal7/robust/encoded/serial.npz"),
    )
    args = p.parse_args()
    entries = identify(
        [
            args.donor,
            *sorted(args.original.rglob("serial.npz")),
            *sorted(args.restored.rglob("serial.npz")),
        ]
    )
    index = args.root / "inputs/paths.json"
    index.parent.mkdir(exist_ok=True, parents=True)
    files = {k: str(v) for k, v in entries.items()}
    if index.exists() and json.loads(index.read_text()) != files:
        raise ValueError("Use a new output directory for different source files")
    if not index.exists():
        index.write_text(json.dumps(files, indent=2))
    print(len(entries), "verified files", Counter(k.split("-")[0] for k in entries))
    results = []
    with (args.root / "audit.csv").open("x", newline="") as log:
        for name, path in sorted(entries.items(), key=lambda p: p[0].split("-", 1)[1]):
            row = verify(name, path)
            if not results:
                out = csv.DictWriter(log, fieldnames=list(row))
                out.writeheader()
            out.writerow(row)
            log.flush()
            results.append(row)
            print(
                len(results),
                name,
                row["native_success"],
                row["native_reason"],
                flush=True,
            )
    print("passed", sum(r["native_success"] for r in results), "of", len(results))
    audit_motion(args.root)


if __name__ == "__main__":
    main()
