"""Structural precheck only. Never grants training or physical sign-off."""

import csv, hashlib, itertools, json, math, sys, re
from pathlib import Path
from collections import Counter

DIMENSIONS = dict(
    module="shoulder hand trunk hip knee foot".split(),
    variant="high_bar low_bar bench conventional sumo".split(),
    phase="start bearing transition finish release".split(),
    side=["l", "r"],
    load=["unloaded", "light", "20kg"],
    layer="structure active reach loaded external".split(),
)
COLUMNS = [*DIMENSIONS, "muscle", "axis", "metric"]
FIELDS = [
    *COLUMNS,
    "body_hash",
    "required",
    "limit",
    "op",
    "unit",
    "value",
    "status",
    "evidence",
    "sha256",
    "reason",
]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def grid():
    return set(itertools.product(*DIMENSIONS.values()))


def key(r):
    if any(not isinstance(r[k], str) or not r[k].strip() for k in COLUMNS):
        raise ValueError("incomplete identity")
    return tuple(r[k] for k in COLUMNS)


def index(rows):
    out = {}
    for row in rows:
        k = key(row)
        if k in out:
            raise ValueError("duplicate evidence key")
        out[k] = row
    return out


def check(root, expected):
    root = root.resolve()
    protocol = root / "protocol.json"
    if digest(protocol) != expected:
        raise ValueError("protocol changed")
    p = json.loads(protocol.read_text())
    body = p["body_hash"]
    if not re.fullmatch("[a-f0-9]{64}", body):
        raise ValueError("body hash")
    if digest(root / "manifest.json") != p["manifest_sha256"]:
        raise ValueError("manifest changed")
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["body_hash"] != body:
        raise ValueError("manifest body")
    for field in ("scene", "toolchain", "solver", "licenses", "rebuild"):
        if not manifest.get(field):
            raise ValueError(field)
    for field in (
        "initial_states",
        "perturbations",
        "calibration",
        "holdout",
        "light_kg",
    ):
        if not p.get(field):
            raise ValueError(field)
    if not 0 < float(p["light_kg"]) < 20 or float(p["light_kg"]) == 15:
        raise ValueError("light rod")
    cal, test = p["calibration"], p["holdout"]
    if not all(
        isinstance(s, list) and all(isinstance(v, str) and v.strip() for v in s)
        for s in (cal, test)
    ) or set(cal) & set(test):
        raise ValueError("leakage")
    spec = index(p["checks"])
    if {k[: len(DIMENSIONS)] for k in spec} != grid():
        raise ValueError("protocol scope")
    with (root / "coverage.csv").open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError("columns")
        rows = index(reader)
    if rows.keys() != spec.keys():
        raise ValueError("missing or extra checks")
    counts = Counter()
    for k, r in rows.items():
        s = spec[k]
        if (
            r["body_hash"] != body
            or r["required"] != "1"
            or any(r[f] != s[f] for f in ("op", "limit", "unit"))
        ):
            raise ValueError("changed requirement")
        status = r["status"]
        if status not in ("通过", "失败", "未测", "代理") or (
            status != "通过" and not r["reason"].strip()
        ):
            raise ValueError("status")
        op = r["op"]
        limit = float(r["limit"])
        if (
            op not in ("<=", ">=", "==")
            or not math.isfinite(limit)
            or not r["unit"].strip()
        ):
            raise ValueError("threshold")
        if status != "未测":
            trial = (root / r["evidence"]).resolve()
            if (
                not trial.is_relative_to(root / "trials")
                or not trial.is_file()
                or not trial.stat().st_size
                or digest(trial) != r["sha256"]
            ):
                raise ValueError("invalid trial")
            v = float(r["value"])
            if not math.isfinite(v):
                raise ValueError("nonfinite")
            good = {"<=": v <= limit, ">=": v >= limit, "==": v == limit}[op]
            if status == "通过" and not good:
                raise ValueError("false pass")
        counts[status] += 1
    return dict(
        counts=counts, reviewable=counts["通过"] == len(spec), training_authorized=False
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--scope"]:
        print(
            json.dumps(
                dict(
                    dimensions=DIMENSIONS,
                    minimum_cells=len(grid()),
                    fields=FIELDS,
                    training_authorized=False,
                ),
                indent=2,
            )
        )
    else:
        result = check(Path(sys.argv[1]), sys.argv[2])
        print(json.dumps(result, ensure_ascii=False))
        sys.exit(0 if result["reviewable"] else 1)
