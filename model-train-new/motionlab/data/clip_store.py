"""Append-only demonstration files with embedded provenance and separate failed recipes."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import numpy as np

from motionlab.data.reference_plan import band, proposal
from motionlab.infra.storage import digest, safe_file

SCHEMA = "myofullbody-kinematics/v2"
PATTERN = re.compile(r"^trial-([0-9]{7})-([0-9]{3})\.(json|npz)$")


def encode(record):
    return (
        json.dumps(
            record,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda value: value.item(),
        )
        + "\n"
    ).encode("utf-8")


def save_json(disk, name, record, *, replace=False):
    raw = encode(record)
    return disk.publish(name, len(raw), lambda f: f.write(raw), replace=replace)


def array_digest(arrays):
    h = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        a = np.asarray(value)
        if a.dtype.hasobject:
            raise ValueError("No pickle payloads")
        h.update(encode([name, a.shape, str(a.dtype)]))
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def read_clip(path):
    safe_file(path)
    with np.load(path, allow_pickle=False) as saved:
        record = json.loads(str(saved["record"]))
        arrays = {k: saved[k] for k in saved.files if k != "record"}
    if record["schema"] != SCHEMA or array_digest(arrays) != record["content"]:
        raise ValueError("Corrupt or incompatible demonstration")
    if record.get("metrics", {}).get("inverse_complete"):
        check_inverse(record["metrics"], arrays)
    return record, arrays


def check_inverse(row, arrays):
    n = len(arrays["qpos"])
    if (
        n < 1
        or not row.get("inverse_complete")
        or row.get("inverse_samples") != n
        or row.get("inverse_bad_ticks") != 0
        or not np.array_equal(arrays["inverse_ticks"], np.arange(n))
    ):
        raise ValueError("Incomplete inverse dynamics coverage")
    residuals, foot = arrays["inverse_residuals"], arrays["inverse_foot_N"]
    if (
        residuals.shape != (n, 3)
        or foot.shape != (n, 2)
        or not np.isfinite(residuals).all()
        or not np.isfinite(foot).all()
        or np.any(
            residuals.max(axis=0)
            != [
                row["force_residual_N"],
                row["moment_residual_Nm"],
                row["joint_residual_Nm"],
            ]
        )
        or foot.min() != row["min_estimated_foot_N"]
    ):
        raise ValueError("Invalid inverse dynamics summary")


def save_trial(disk, record, arrays):
    case = record["case"]
    name = f"trial-{case['slot']:07d}-{case['attempt']:03d}"
    if record["reasons"]:
        if arrays is not None:
            raise ValueError("Do not keep a failed trajectory")
        save_json(disk, name + ".json", record)
        return None
    record = dict(
        record,
        content=array_digest(arrays),
        motion=array_digest(dict(qpos=arrays["qpos"])),
    )

    def write(f):
        np.savez_compressed(f, record=encode(record).decode(), **arrays)

    def verify(p):
        info, _ = read_clip(p)
        if encode(info) != encode(record):
            raise ValueError("Archive metadata changed")

    size = sum(np.asarray(value).nbytes for value in arrays.values())
    file = name + ".npz"
    checksum = disk.publish(file, size + 1024**2, write, validate=verify)
    return dict(**record, file=file, sha256=checksum)


def validate(records):
    """Keep both the entire person and each local footprint cell in one partition."""
    slots = set()
    motions = set()
    shapes = {}
    stances = {}
    techniques = set()
    for row in records:
        c = row["case"]
        if "measured_grade" in c and (
            row["metrics"]["achieved"] != c["measured_grade"]
            or not row["metrics"].get("inverse_complete")
        ):
            raise ValueError("Unverified measured depth")
        shape = tuple(c["shape"])
        key = (shape, c["width"], c["toe"], c["arms"], c["depth"], c["shin"], c["rise"])
        for table, k in ((shapes, shape), (stances, band(c["width"], c["toe"]))):
            if table.setdefault(k, c["split"]) != c["split"]:
                raise ValueError("Split overlap")
        if c["slot"] in slots or row["motion"] in motions or key in techniques:
            raise ValueError("Duplicate identity, motion or recipe")
        slots.add(c["slot"])
        motions.add(row["motion"])
        techniques.add(key)


def recover(root, plan, builder=proposal):
    """Rebuild the catalogue from atomic per-attempt writes even after SIGKILL."""
    accepted = []
    rejects = []
    occupied = set()
    attempts = Counter()
    for path in sorted(root.glob("trial-*")):
        match = PATTERN.fullmatch(path.name)
        if not match:
            raise ValueError("Unexpected trial path")
        slot, idx = map(int, match.groups()[:2])
        if slot in occupied or idx != attempts[slot]:
            raise ValueError("Trial history is not contiguous")
        safe_file(path)
        if path.suffix == ".npz":
            info, _ = read_clip(path)
            if info["reasons"]:
                raise ValueError("Rejected sample in the accepted partition")
            accepted.append(dict(info, file=path.name, sha256=digest(path)))
            occupied.add(slot)
        else:
            info = json.loads(path.read_bytes())
            if not info["reasons"]:
                raise ValueError("Missing accepted trajectory")
            rejects.append(info)
        if info["case"] != builder(plan, slot, idx) or info["schema"] != SCHEMA:
            raise ValueError("Recipe differs on resume")
        attempts[slot] += 1
    validate(accepted)
    return accepted, rejects, attempts


def catalogue(root):
    raw = json.loads((Path(root) / "catalogue.json").read_text())
    if raw["schema"] != SCHEMA or not raw["complete"]:
        raise ValueError("Need a completed demonstration library")
    records = raw["records"]
    recipe = Path(root) / "recipe.json"
    if digest(recipe) != raw["recipe_sha256"]:
        raise ValueError("Recipe changed")
    screened = set(raw.get("screened_out", []))
    slots = {x["case"]["slot"] for x in records}
    spec = json.loads(recipe.read_text())
    plan = spec["plan"]
    development = "fixed" in plan
    if spec.get("inverse_check") == "all-2ms" and any(
        not row["metrics"].get("inverse_complete") for row in records
    ):
        raise ValueError("Missing per-tick inverse dynamics")
    if plan.get("balanced"):
        from motionlab.data.balanced import balanced

        for row in records:
            c = row["case"]
            if c != balanced(plan, c["slot"], c["attempt"]):
                raise ValueError("Balanced slot differs from recipe")
    if development:
        if raw.get("usage") != "development" or any(
            x["case"]["split"] != "development" for x in records
        ):
            raise ValueError("Screening panel must stay in development")
    elif screened or raw.get("usage"):
        raise ValueError("Only independent screening panels allow excluded slots")
    if slots & screened or slots | screened != set(range(raw["target"])):
        raise ValueError("Incomplete slot coverage")
    validate(records)
    return records


def load_record(root, row):
    if not PATTERN.fullmatch(row["file"]):
        raise ValueError("Invalid clip filename")
    clip = Path(root) / row["file"]
    if digest(clip) != row["sha256"]:
        raise ValueError("Trajectory bytes changed")
    info, data = read_clip(clip)
    if {**info, "file": row["file"], "sha256": row["sha256"]} != row or info["reasons"]:
        raise ValueError("Catalogue disagrees with trajectory")
    return data
