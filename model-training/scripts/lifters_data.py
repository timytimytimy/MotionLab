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
        "descent": max(2, peak - 25),
        "late": peak - 4,
    }
    return {k: min(len(depth) - 8, i) for k, i in positions.items()}


def queue(a, parent):
    with np.load(parent) as d:
        if "metadata" in d:
            raise ValueError("a recovery is not a nominal parent")
        offsets = events(d["depth"])
        native = "web_subject" in d
        if native:
            offsets["early"] = offsets["descent"]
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
        if native:
            cmd = [
                sys.executable,
                "-u",
                "scripts/web_recovery.py",
                a.source,
                a.student,
                parent,
                path,
                "--event",
                "late" if event == "descent" else event,
                "--start",
                str(start),
                "--force",
                str(a.force),
            ]
        elif event == "descent":
            raise ValueError("requires Web native branch")
        elif not a.geometry:
            raise ValueError("tensor geometry required for standard body")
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
    hip_axes = None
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
            parents.add((sha, s, g, str(d["knee_model"])))
            clip_path = path.parent.parent / "clip.json"
            source_shape = None
            if clip_path.exists():
                clip = json.loads(clip_path.read_text())["clips"][0]
                source_shape = clip.get("subject", {}).get("actual")
            if (
                "web_subject" in d
                and source_shape != json.loads(str(d["web_subject"]))["actual"]
            ):
                raise ValueError("reference and physical subject disagree")
            abduction = None
            if "web_subject" in d:
                if hip_axes is None:
                    from high_knee import original

                    m = original()
                    hip_axes = [
                        m.joint("hip_adduction_" + side).qposadr[0] for side in "rl"
                    ]
                abduction = (
                    -np.rad2deg(d["qpos"][1 + int(d["depth"].argmax()), hip_axes])
                ).tolist()
            rows.append(
                {
                    "bottom_hip_abduction_deg_rl": abduction,
                    "web_inward_deg": clip.get("inward")
                    if clip_path.exists()
                    else None,
                    "web_dimensions_m": source_shape,
                    "physics_profile": str(d["knee_model"]),
                    "physical_dimensions_m": json.loads(str(d["web_measured"]))
                    if "web_subject" in d
                    else None,
                    "hip_prior_deg": clip.get("hip_prior")
                    if clip_path.exists()
                    else None,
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
        if not a.student:
            raise ValueError("need student")
        for parent in selected:
            queue(a, parent)
    for path in [*a.pairs, *sorted(a.out.glob("pairs/*/*/*/verified.npz"))]:
        with np.load(path) as d:
            s, g, r = admit(d, names)
            if not r or (r["parent"], s, g, str(d["knee_model"])) not in parents:
                raise ValueError("wrong family")
            token = hashlib.sha256(d["x"].tobytes() + d["u"].tobytes()).hexdigest()
            if token in seen:
                raise ValueError("duplicate branch")
            seen.add(token)
            rows.append(
                {
                    "kind": "recovery",
                    "physics_profile": str(d["knee_model"]),
                    "path": str(path),
                    "sha": fingerprint(path),
                    "stance": s,
                    "goal": g,
                    "frames": len(d["x"]),
                    "parent": r["parent"],
                    "student": r["student"],
                    "baseline": r["baseline"],
                    "event": r["event"],
                    "start": r["start"],
                    "stop": r["stop"],
                    "impulse_Ns": r.get("impulse_Ns"),
                    "visits": r.get("visits"),
                    "lock": int(d["metrics"][-1, 5]),
                }
            )
    counts = {
        key: sum(r["kind"] == key for r in rows) for key in ("nominal", "recovery")
    }
    counts["conditions"] = len(
        {(r["physics_profile"], r["stance"], r["goal"]) for r in rows}
    )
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
        choices=[
            "front",
            "back",
            "left",
            "right",
            "early",
            "late",
            "asymmetry",
            "descent",
        ],
    )
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--seed", type=int, default=27)
    cli.add_argument("--force", type=float, default=6.0)
    inventory(cli.parse_args())
