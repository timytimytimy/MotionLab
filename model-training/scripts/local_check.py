"""Portable read-only CPU 135 audit. No simulation or network access by default."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRAMES = [240, 654, 1080, 1496, 1911]


def rows(path):
    with path.open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def require(ok, label):
    if not ok:
        raise ValueError(label)


def compare(expected, actual):
    require(len(actual) == len(expected) == 5, "incomplete replay")
    for a, b in zip(expected, actual):
        for key in ("frame", "kg", "reason", "stop", "truncated", "replay_20ms",
                    "duration_ms", "together_ms", "end_together"):
            require(a[key] == b[key], (key, a[key], b[key]))
        for key in ("bar_100_mm", "end_bar_mm", "max_overlap_mm", "remote_mm",
                    "min_rear_N", "max_foot_move_mm"):
            require(abs(float(a[key]) - float(b[key])) < 1e-5, (key, a[key], b[key]))


def audit(folder, replay=None):
    for kg in (5, 20):
        body, half, session, trace = [
            rows(folder / f"{stem}_{kg}.csv")
            for stem in ("body", "half", "session", "history")
        ]
        for table in (body, half, session):
            require([int(r["frame"]) for r in table] == FRAMES, "frame order")
        require(len(trace) == 1000, "missing trace")
        for i, (a, b, c) in enumerate(zip(body, half, session)):
            f = FRAMES[i]
            require(int(a["mass"]) == int(b["kg"]) == int(c["kg"]) == kg, "load")
            require(a["ticks"] == "200" and b["ticks"] == "400" and not a["reason"]
                    and not b["reason"] and c["replay_20ms"] == "True", f)
            v = z = 0.0
            for j, t in enumerate(trace[i * 200:(i + 1) * 200], 1):
                require(int(t["frame"]) == f and int(t["tick"]) == j, (f, j))
                force = sum(float(t[k]) for k in ("l", "r", "back"))
                v += (force / kg - 9.81) * 0.0005
                z += v * 0.5
                require(math.isfinite(z) and abs(z - float(t["bar_mm"])) < 1e-5, (f, j, z))
            require(abs(z - float(a["bar_mm"])) < 1e-5 and
                    abs(z - float(c["bar_100_mm"])) < 1e-5, f)
        if replay:
            compare(session, rows(replay / f"session_{kg}.csv"))
        print(f"{kg} kg | 1000 samples OK | 250 ms reached "
              f"{sum(x['duration_ms'] == '250' for x in session)}/5")
    print("CPU 135 evidence OK. Formal RL not approved.")


def private_check(private):
    assets = json.loads((ROOT / "local-assets.json").read_text())
    issues = []
    for name, digest in assets.items():
        p = private / name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            issues.append(name)
    for line in (ROOT / "requirements-replay.txt").read_text().splitlines():
        name, version = line.split("==")
        try:
            if importlib.metadata.version(name) != version:
                issues.append(line)
        except importlib.metadata.PackageNotFoundError:
            issues.append(line)
    require(not issues, "missing or mismatched: " + ", ".join(issues))
    print(f"{len(assets)} private inputs and pinned package versions OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, default=ROOT / "handbook/cpu-v135")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--physics", action="store_true")
    args = parser.parse_args()
    audit(args.evidence_dir, args.replay)
    if args.physics:
        require(os.getenv("MOTIONLAB_PRIVATE"), "set MOTIONLAB_PRIVATE to the unpacked folder")
        private_check(Path(os.environ["MOTIONLAB_PRIVATE"]))
