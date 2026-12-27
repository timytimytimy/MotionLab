"""Materialize a training-only catalogue and queue physics-verified DAgger branches."""

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from lifters_corpus import admit
from web_ppo import fingerprint, load


def events(depth):
    # Identify timing only for placing disturbances, never for policy inputs.
    peak = int(np.argmax(depth))
    if peak < 10 or peak + 12 >= len(depth):
        raise ValueError("no branch interval")
    rise = peak + int(np.argmin(abs(depth[peak:] - depth[peak] * 0.45)))
    positions = {
        "front": rise,
        "back": rise,
        "left": rise,
        "right": rise,
        "asymmetry": peak + 5,
        "early": max(0, peak - 19),
        "late": peak - 4,
    }
    return {k: min(len(depth) - 8, i) for k, i in positions.items()}


def queue(a, parent):
    with np.load(parent) as d:
        if "metadata" in d:
            raise ValueError("a recovery is not a nominal parent")
        offsets = events(d["depth"])
    folder = a.out / "pairs" / fingerprint(parent) / fingerprint(a.student)
    folder.mkdir(parents=True, exist_ok=True)

    def run(event):
        start = offsets[event]
        path = folder / f"{event}-{start}-{a.force:g}-{a.seed}"
        if path.exists():
            return
        cmd = [
            sys.executable,
            "-u",
            "scripts/lifters_recovery.py",
            a.source,
            a.student,
            parent,
            a.geometry,
            path,
            "--event",
            event,
            "--start",
            str(start),
            "--force",
            str(a.force),
            "--seed",
            str(a.seed),
        ]
        with Path(str(path) + ".log").open("w") as f:
            result = subprocess.run(
                cmd, stdout=f, stderr=subprocess.STDOUT, check=False
            )
        print(
            event,
            "accepted"
            if result.returncode == 0 and (path / "verified.npz").exists()
            else "not admitted",
            flush=True,
        )

    with ThreadPoolExecutor(a.jobs) as workers:
        list(workers.map(run, dict.fromkeys(a.events)))


def inventory(a):
    names = load(a.source)["names"]
    rows = []
    seen = set()
    parents = set()
    a.out.mkdir(parents=True, exist_ok=True)
    selected = list(a.nominal)
    if a.bank:
        for p in sorted(a.bank.glob("*/result.json")):
            if json.loads(p.read_text())["verified"]:
                selected.append(p.parent / "attempt/bc/verified.npz")
    for path in selected:
        with np.load(path) as d:
            s, g, r = admit(d, names)
            if r:
                raise ValueError("expected nominal")
            sha = fingerprint(path)
            token = hashlib.sha256(d["u"].tobytes()).hexdigest()
            if token in seen:
                raise ValueError("duplicate trajectory")
            seen.add(token)
            parents.add((sha, s, g))
            clip_path = path.parent.parent / "clip.json"
            source_shape = None
            if clip_path.exists():
                clip = json.loads(clip_path.read_text())["clips"][0]
                source_shape = clip.get("subject", {}).get("actual")
            rows.append(
                {
                    "web_dimensions_m": source_shape,
                    "physics_profile": "standard-438",
                    "kind": "nominal",
                    "path": str(path),
                    "sha": sha,
                    "stance": s,
                    "goal": g,
                    "frames": len(d["x"]),
                    "depth_mm": float(d["depth"].max()),
                    "bottom_step": int(d["depth"].argmax()),
                    "lock": int(d["lock"]),
                }
            )
    if a.events:
        if not a.student or not a.geometry:
            raise ValueError("need student and geometry")
        for parent in selected:
            queue(a, parent)
    for path in [*a.pairs, *sorted(a.out.glob("pairs/*/*/*/verified.npz"))]:
        with np.load(path) as d:
            s, g, r = admit(d, names)
            if not r or (r["parent"], s, g) not in parents:
                raise ValueError("wrong family")
            token = hashlib.sha256(d["x"].tobytes() + d["u"].tobytes()).hexdigest()
            if token in seen:
                raise ValueError("duplicate branch")
            seen.add(token)
            rows.append(
                {
                    "kind": "recovery",
                    "path": str(path),
                    "sha": fingerprint(path),
                    "stance": s,
                    "goal": g,
                    "frames": len(d["x"]),
                    "parent": r["parent"],
                    "student": r["student"],
                    "baseline": r["baseline"],
                    "event": r["event"],
                    "lock": int(d["metrics"][-1, 5]),
                }
            )
    counts = {
        key: sum(r["kind"] == key for r in rows) for key in ("nominal", "recovery")
    }
    counts["conditions"] = len({(r["stance"], r["goal"]) for r in rows})
    counts["frames"] = sum(r["frames"] for r in rows)
    dest = a.out / "catalog.json"
    temp = a.out / "catalog.pending"
    temp.write_text(json.dumps({"counts": counts, "train": rows}, indent=2))
    temp.replace(dest)
    print(counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    for opt in ("student", "geometry", "bank"):
        cli.add_argument("--" + opt, type=Path)
    for opt in ("nominal", "pairs"):
        cli.add_argument("--" + opt, nargs="+", type=Path, default=[])
    cli.add_argument(
        "--events",
        nargs="+",
        choices=["front", "back", "left", "right", "early", "late", "asymmetry"],
    )
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--seed", type=int, default=27)
    cli.add_argument("--force", type=float, default=6.0)
    inventory(cli.parse_args())
