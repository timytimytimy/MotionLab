"""CPU inventory before booking a GPU. Keep per-file paths and motion arrays private."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from w0_check import BASE, CKPT, REV, check, indices, manifest_report

SHA = "b231d9bc15d4ca047465a8b66ac30755b9e6a2715652cd4c9ef2c9dcb5922c02"


# One aggregate of the pinned upstream paths and their Hub LFS digests.
# No per-clip manifest, subject names, motion arrays or private paths published.
DATASET = "c3327a8013bf5213d0afe736f68b6393da10d84a"
KIT_TREE = "1d6d4f6d0bfd1d21e5a9c813593ff4f1d1c28dfcad137a5ba8638411df6458d2"
LISTS = {
    "train": "78aea17034391ca193b7034f22fefed5f20b6ebcbff1ea881817412b32d44e89",
    "test": "22d8dc0550d7be7c28a10f5b4bcebf10d8e7aba76cd73a3954a62c875957fa56",
}


def inventory_digest(files):
    h = hashlib.sha256()
    root = BASE.resolve()
    for p in sorted(files, key=lambda path: path.relative_to(root).as_posix()):
        with p.open("rb") as fp:
            digest = hashlib.file_digest(fp, "sha256").hexdigest()
        h.update(f"{p.relative_to(root).as_posix()}\0{digest}\n".encode())
    return h.hexdigest()


def inspect_clip(path):
    with np.load(path, allow_pickle=False) as raw:
        q = raw["qpos"]
        hz = raw["frequency"].item()
        names = raw["joint_names"].tolist()
        types = raw["jnt_type"].tolist()
        check(
            all(isinstance(n, str) and n.strip() for n in names)
            and raw["jnt_type"].dtype.kind in "iu"
            and len(names) == len(set(names)) == len(types) == 83
            and types[0] == 0
            and set(types[1:]) <= {2, 3},
            "joint schema",
        )
        check(
            hz == 100
            and q.dtype.kind == "f"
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
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    check(rev == REV, "wrong W0 checkout")
    scoped = ("src", "tests", "pyproject.toml", "uv.lock", "third_party")
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", *scoped],
        text=True,
    )
    check(not status, "modified upstream source, tests, submodule or dependencies")
    sub = subprocess.check_output(["git", "submodule", "status"], text=True)
    check(
        sub.startswith(
            " 2d686957aefd5739cf4d2859a6acfd94c8f84400 third_party/MS-Human-700"
        ),
        "wrong or absent MS-Human-700 submodule",
    )
    for split, expected in LISTS.items():
        path = BASE / f"kit_kinesis_{split}.txt"
        check(
            hashlib.sha256(path.read_bytes()).hexdigest() == expected,
            "modified KIT split",
        )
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
    tree = inventory_digest(seen) if not any(missing.values()) else None
    ready = tree == KIT_TREE and not cross and len(layouts) == 1
    return result | {
        "revision": rev,
        "dataset_rev": DATASET,
        "tree_sha256": tree,
        "tree_matches": tree == KIT_TREE,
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
