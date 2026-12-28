"""Append-only provenance for supervised squats. Never label unverified visits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

INDEX = Path(__file__).with_suffix(".json")


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_map(meta):
    names = meta["conditions"]
    if (
        not names
        or len(names) != len(set(names))
        or len(names) != meta["condition_count"]
    ):
        raise ValueError("Missing or duplicated student condition")
    if [row["key"] for row in meta["labels"]] != names[1:]:
        raise ValueError("Condition order does not match verified sources")
    return {names[0]: meta["donor"], **{r["key"]: r["source"] for r in meta["labels"]}}


def check_index(index):
    items = index["conditions"]
    if index["schema"] not in (1, 2) or not items or items[0]["kind"] != "donor":
        raise ValueError("Invalid supervision ledger")
    keys = [r["case"] for r in items]
    if (
        len(set(keys)) != len(keys)
        or not set(index["feedback"]) <= set(keys[1:])
        or len(set(index["feedback"])) != len(index["feedback"])
    ):
        raise ValueError("Invalid ledger keys")
    for item in items[1:]:
        folder = Path(item["folder"])
        if (
            folder.is_absolute()
            or ".." in folder.parts
            or folder.name != item["case"]
            or item["kind"] != "muscle"
        ):
            raise ValueError("Invalid supervised data path")
        if index["schema"] == 2:
            fields = ["sha256", "states"]
            if item["case"] in index["feedback"]:
                fields += ["interior", "visits"]
            if any(len(item.get(f, "")) != 64 for f in fields):
                raise ValueError("Missing historical fingerprint")
    return index


def ledger(path=INDEX):
    return check_index(json.loads(path.read_text()))


def require_history(meta, *, index=None, previous=None):
    index = ledger() if index is None else check_index(index)
    config = ("mujoco", "period", "block", "goal")
    if (
        any(index[k] != meta[k] for k in config)
        or meta["conditions"][0] != index["conditions"][0]["case"]
    ):
        raise ValueError("Student task or donor changed")
    current = source_map(meta)
    required = {r["case"]: r["sha256"] for r in index["conditions"]}
    if previous is not None:
        if any(previous[k] != meta[k] for k in config):
            raise ValueError("Predecessor task changed")
        previous_ids = source_map(previous)
        if any(current.get(k) != v for k, v in previous_ids.items()):
            raise ValueError("Student omitted or replaced predecessor data")
    for k, h in required.items():
        if current.get(k) != h:
            raise ValueError(f"Missing or changed historical supervision: {k}")
    return len(current)


def accumulated_folders(base, root, additions, index=None):
    index = ledger() if index is None else check_index(index)
    known = source_map(base)
    for name, h in known.items():
        if {q["case"]: q["sha256"] for q in index["conditions"]}.get(name) != h:
            raise ValueError("Mismatched base student")
    ordered = {
        x["case"]: root / x["folder"]
        for x in index["conditions"][1:]
        if x["case"] not in known
    }
    supplied = set()
    for folder in additions:
        k = folder.name
        if k in supplied or k in known:
            raise ValueError("Duplicate training source")
        supplied.add(k)
        ordered[k] = folder
    missing = [str(p) for p in ordered.values() if not (p / "admission.json").is_file()]
    if missing:
        raise FileNotFoundError(
            f"Restore historical verified examples first: {missing[:3]}"
        )
    return list(ordered.values())


def check_states(index, name, states):
    expected = next(
        (r.get("states") for r in index["conditions"] if r["case"] == name), None
    )
    if expected and expected != hashlib.sha256(states.tobytes()).hexdigest():
        raise ValueError(f"Changed historical states: {name}")


def audit(original, root, meta, index=None):
    index = ledger() if index is None else check_index(index)
    total = require_history(meta, index=index)
    if total != len(index["conditions"]):
        raise ValueError("Register and verify additional data before publishing")
    report = []
    for row in index["conditions"]:
        name = row["case"]
        if row["kind"] == "donor":
            h = file_hash(original / "donor.pt")
            report.append({"case": name, "source": h, "kind": "donor"})
        else:
            folder = row["folder"]
            d = (original if folder.startswith("original/") else root) / folder
            admitted = json.loads((d / "admission.json").read_text())
            spec = json.loads((d / "subject.json").read_text())
            # Early admission.case was a folder name such as width230.
            identity = "-".join(f"{v:g}" for v in (spec["width"], *spec["shape"]))
            if not admitted["admitted"] or spec["key"] != name or identity != name:
                raise ValueError(f"Invalid original admission: {name}")
            with (
                np.load(d / "serial.npz", allow_pickle=False) as run,
                np.load(d / "search.npz", allow_pickle=False) as search,
            ):
                u = run["u"]
                if (
                    u.shape != (meta["period"], 354)
                    or not np.isfinite(u).all()
                    or u.min() < 0
                    or u.max() > 1
                    or not np.array_equal(u, search["u"])
                ):
                    raise ValueError(f"Invalid verified muscle tape: {name}")
                h = hashlib.sha256(u.tobytes()).hexdigest()
                states = hashlib.sha256(run["states"].tobytes()).hexdigest()
            r = {"case": name, "source": h, "kind": "muscle", "states": states}
            if name in index["feedback"]:
                for part, filename, field in (
                    ("interior", "impulses.npz", "actions"),
                    ("visits", "branches.npz", "source"),
                ):
                    if json.loads((d / part / "config.json").read_text())[field] != h:
                        raise ValueError(f"Different correction source: {name}")
                    r[part] = file_hash(d / part / filename)
            for field in ("states", "interior", "visits"):
                if field in row and row[field] != r.get(field):
                    raise ValueError(f"Changed {field} for {name}")
            if "source_model" in row and (
                admitted.get("source_model") != row["source_model"]
                or admitted.get("source_type") != "verified_student"
                or admitted.get("success") != 1
                or admitted.get("uninterrupted_ticks") != meta["period"]
            ):
                raise ValueError(f"Changed verified student lineage: {name}")
            report.append(r)
        if h != row["sha256"]:
            raise ValueError(f"Source hash mismatch: {name}")
    return {
        "ledger": hashlib.sha256(
            (json.dumps(index, indent=2) + "\n").encode()
        ).hexdigest(),
        "count": total,
        "corrections": len(index["feedback"]),
        "records": report,
    }


def register(original, root, meta, folders, index=None):
    """Return a new cumulative ledger. Never mutate the preceding release."""
    from copy import deepcopy

    from motionlab.data.cohort import labels, training
    from motionlab.data.cohort import original as original_cases

    prior = ledger() if index is None else check_index(index)
    require_history(meta, index=prior)
    allowed = set(labels(training(labels(original_cases()), 1024)))
    old = {x["case"] for x in prior["conditions"]}
    current = source_map(meta)
    extra = set(current) - old
    supplied = {p.name: p for p in folders}
    if len(supplied) != len(folders) or extra != set(supplied) or not extra <= allowed:
        raise ValueError("Register exactly the new training examples once")
    merged = deepcopy(prior)
    merged["schema"] = 1
    for key in meta["conditions"]:
        if key not in extra:
            continue
        path = supplied[key].resolve().relative_to(root.resolve())
        data = json.loads((root / path / "admission.json").read_text())
        row = {
            "case": key,
            "kind": "muscle",
            "folder": str(path),
            "sha256": current[key],
        }
        if data.get("source_type") == "verified_student":
            row["source_model"] = data["source_model"]
        merged["conditions"].append(row)
    info = audit(original, root, meta, merged)
    for row, report in zip(merged["conditions"], info["records"], strict=True):
        row.update(
            {k: report[k] for k in ("states", "interior", "visits") if k in report}
        )
    merged["schema"] = 2
    return check_index(merged)


def audit_arguments(p):
    for key in ("original", "root", "metadata", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--register", type=Path, help="Write a new verified ledger")
    p.add_argument("--new", type=Path, nargs="+", default=[])


def run_audit(p, args):
    meta = json.loads(args.metadata.read_text())
    if args.new and not args.register:
        p.error("--new requires --register")
    updated = (
        register(args.original, args.root, meta, args.new)
        if args.register
        else ledger()
    )
    result = audit(args.original, args.root, meta, updated)
    if args.register:
        with args.register.open("x") as f:
            f.write(json.dumps(updated, indent=2) + "\n")
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
    print(
        "Verified",
        result["count"],
        "entries and",
        result["corrections"],
        "sets of measured responses.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    audit_arguments(p)
    run_audit(p, p.parse_args())
