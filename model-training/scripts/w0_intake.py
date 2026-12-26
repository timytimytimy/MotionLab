"""CPU inventory before booking a GPU. Keep per-file paths and motion arrays private."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from w0_check import BASE, CKPT, check, indices, manifest_report

SHA = "b231d9bc15d4ca047465a8b66ac30755b9e6a2715652cd4c9ef2c9dcb5922c02"


def inspect_clip(path):
    with np.load(path, allow_pickle=False) as raw:
        q = raw["qpos"]
        hz = raw["frequency"].item()
        names = raw["joint_names"].tolist()
        types = raw["jnt_type"].tolist()
        check(
            len(names) == len(set(names)) == len(types) == 83
            and types[0] == 0
            and set(types[1:]) <= {2, 3},
            "joint schema",
        )
        check(
            np.isfinite(hz)
            and hz > 0
            and q.ndim == 2
            and len(q) >= 2
            and q.shape[1] == 89
            and np.isfinite(q).all(),
            "state",
        )
        check(
            np.allclose(np.linalg.norm(q[:, 3:7], axis=1), 1, atol=1e-5, rtol=0),
            "quaternion",
        )
        layout = (tuple(names), tuple(types))
        return len(q), layout, hashlib.sha256(q.astype("<f8").tobytes()).digest()


def audit(weights):
    result = manifest_report()
    files = indices()
    users = {}
    seen = set()
    duplicates = 0
    frames = 0
    layouts = set()
    for split in ["train", "test"]:
        paths = [
            x.split("#", 1)[0].strip()
            for x in (BASE / f"kit_kinesis_{split}.txt").read_text().splitlines()
        ]
        users[split] = {(BASE / x).resolve() for x in paths if x}
    seen_hash = {}
    cross = 0
    for p in files:
        if not p.is_file():
            continue
        n, layout, digest = inspect_clip(p)
        split = "train" if p in users["train"] else "test"
        if digest in seen_hash:
            duplicates += 1
            cross += int(seen_hash[digest] != split)
        else:
            seen_hash[digest] = split
        seen.add(p)
        frames += n
        layouts.add(layout)
    with weights.open("rb") as fp:
        check(hashlib.file_digest(fp, "sha256").hexdigest() == SHA, "weights")
    missing = {k: len(v - seen) for k, v in users.items()}
    ready = not any(missing.values()) and not cross and len(layouts) == 1
    return result | {
        "present": len(seen),
        "frames": frames,
        "missing": missing,
        "layouts": len(layouts),
        "identical_qpos": duplicates,
        "cross_split_qpos": cross,
        "weight_digest_ok": True,
        "inventory_complete": ready,
        "training_authorized": False,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, default=CKPT)
    report = audit(cli.parse_args().weights)
    print(json.dumps(report, indent=2))
    sys.exit(int(not report["inventory_complete"]))
