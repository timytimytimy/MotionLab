"""Prepare a bounded closeout manifest. The repository retention tool owns removal."""

import argparse
import hashlib
import json
from pathlib import Path

from .results import BASE, COVER, REPEAT, load, report


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def command(name, row):
    prefix = name.split("-")[0]
    variant = name.split("-", 1)[1]
    if prefix in {"s56r", "s56c"}:
        prefix, variant = name.rsplit("-", 1)
    coverage = " --coverage" if name.startswith("s56c-") else ""
    axes = " --tapes repro/axes.npz" if variant == "synergy" else ""
    study = '"$PY" -m motionlab.experiments.studies.learning_signal.'
    return (
        f"{study}run {prefix} {variant.replace('-', '_')} --seed {row['seed']}"
        f'{coverage}{axes} --deadline "$limit" && '
        f'{study}audit {name} --deadline "$limit" && '
        f'{study}milestones {name} --workers {8 if coverage else 10} --deadline "$limit"'
    )


def closeout(data, out, revision, *, write=False):
    """The development panel may nominate a diagnostic but cannot change production."""
    records = report(data, out, BASE + REPEAT + COVER)
    # Retain one reproducible, resumable example for the recovered skill.
    # Never select using expanded or holdout results.
    specialists = [
        r
        for r in records
        if r["target16"]
        and r["name"] in COVER
        and r["protected_covered"] == 94
        and r["name"].endswith("-focus")
    ]
    if not specialists:
        raise ValueError("No recovered specialist, review manually")
    best = max(
        specialists, key=lambda r: (r["old16"], r["demo16"], r["all16"], -r["seed"])
    )
    plans = {}
    for row in records:
        name = row["name"]
        d = data / name
        config = load(d / "config.json")
        if (
            config["warm"]
            or config["resume"]
            or any(
                (d / x).exists()
                for x in (".active", ".keep", "retention.json", "decision.json")
            )
        ):
            raise ValueError(f"Recheck dependencies or previous closure of {name}")
        hashes = {}
        for tag in ("step4", "step8", "policy"):
            audit = "audit.json" if tag == "policy" else "audit-" + tag + ".json"
            path = d / (tag + ".pt")
            digest = load(d / audit)["sha256"]
            if path.is_symlink() or path.stat().st_nlink != 1 or sha(path) != digest:
                raise ValueError(f"Unverified snapshot {path}")
            hashes[path.name] = digest
        selected = name == best["name"]
        # Candidate adoption here means retention for later verification, never deployment.
        qualify = selected and row["old16"] == 94 and row["all16"] > 94
        plans[name] = {
            "closed": True,
            "dependencies_checked": True,
            "revision": revision,
            "command": command(name, row),
            "environment": "repro/environment.json, repro/gpu.csv, repro/origin.sha256, config.json",
            "seed": row["seed"],
            "inputs": {
                "student": config["student"],
                "cohort": config["cohort"],
                "certificates": config["objective"]["certificates"],
                "cases": "config.json",
            },
            "conclusion": (
                f"Original skills {row['old16']}/94, new {row['added_inner']}, "
                f"target {row['target16']}, total {row['all16']}/256. "
                + (
                    "Preserve the isolated target for regression testing. "
                    if selected
                    else ""
                )
                + "The 68 and 102 demonstration baselines remain untouched."
            ),
            "decision": "adopt" if qualify else "reject",
            "outputs": hashes,
            "best": "policy.pt" if qualify else None,
            "protect": ["policy.pt"] if selected and not qualify else [],
        }
    if write:
        for name, plan in plans.items():
            with (data / name / "decision.json").open("x") as stream:
                json.dump(plan, stream, indent=2)
    print(
        "Selected",
        best["name"],
        best["old16"],
        best["all16"],
        plans[best["name"]]["decision"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--revision", required=True)
    p.add_argument(
        "--write",
        action="store_true",
        help="After closing training, evaluation and dependency review",
    )
    args = p.parse_args()
    closeout(args.data, args.out, args.revision, write=args.write)
