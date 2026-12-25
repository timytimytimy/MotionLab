"""MotionLab W0 checks. Run inside the pinned muscle-supermimic checkout."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

REV = "d629c12fa18fafaa53cce051408e44c922f56bd7"
BASE = Path("data/musclemimic")
CKPT = Path("weights/myofullbody/kit_n4096_euler_sgc100/model_016000.pt")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def indices():
    groups = []
    for split, expected in (("train", 972), ("test", 108)):
        path = BASE / f"kit_kinesis_{split}.txt"
        names = [s.split("#")[0].strip() for s in path.read_text().splitlines()]
        files = [(BASE / n).resolve() for n in names if n]
        check(len(files) == len(set(files)) == expected, f"{split} count or duplicates")
        check(all(p.is_relative_to(BASE.resolve()) and p.suffix == ".npz" for p in files),
              f"{split} path outside data directory or wrong extension")
        groups.append(set(files))
    check(groups[0].isdisjoint(groups[1]), "train/test overlap")
    return sorted(groups[0] | groups[1])


def manifest_report():
    files = indices()
    participants = []
    for split in ("train", "test"):
        lines = (BASE / f"kit_kinesis_{split}.txt").read_text().splitlines()
        paths = [line.split("#", 1)[0].strip() for line in lines]
        participants.append({Path(s).parent.name for s in paths if s})
    return dict(clips=len(files), train_subject_dirs=len(participants[0]),
                test_subject_dirs=len(participants[1]),
                shared_subject_dirs=len(participants[0] & participants[1]))


def expected_names():
    lines = (BASE / "kit_kinesis_test.txt").read_text().splitlines()
    paths = [s.split("#", 1)[0].strip() for s in lines]
    files = [Path(s) for s in paths if s]
    root = Path(os.path.commonpath([f.parent for f in files]))
    return [str(f.relative_to(root).with_suffix("")) for f in files]


def assets():
    import numpy as np
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    check(rev == REV, f"upstream commit differs: {rev}")
    files = indices()
    missing = [p for p in files if not p.is_file()]
    check(not missing, f"{len(missing)} missing, first: {missing[:1]}")
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            check({"qpos", "joint_names", "frequency"} <= set(data.files), str(path))
            q = data["qpos"]
            rate = float(np.asarray(data["frequency"]).item())
            check(math.isfinite(rate) and rate > 0 and q.ndim == 2 and q.shape[0] >= 2
                  and q.shape[1] >= 7 and np.isfinite(q).all(), f"bad trajectory {path}")
    check(CKPT.stat().st_size > 1_000_000, "missing weights or LFS pointer")
    with CKPT.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(revision=rev, files=len(files), local_checkpoint_sha256=digest)


def check_timeline(data, names, failed, alive):
    """Pinned ms-eval records the state BEFORE each step, including the last transition."""
    import numpy as np
    start, length, frames = data["clip_start"], data["clip_len"], data["f"]
    check(all(a.dtype.kind == "i" for a in (start, length, frames))
          and start.shape == length.shape == (len(names),) and frames.shape == alive.shape,
          "invalid clip index arrays")
    ref = data["ref_qpos"]
    check(ref.ndim == 2 and ref.shape[1] >= 7 and np.isfinite(ref).all()
          and (length >= 2).all() and (length <= len(ref)).all()
          and np.array_equal(start, np.cumsum(length, dtype=np.int64) - length)
          and length.sum() == len(ref), "bad reference layout")
    counts = alive.sum(axis=0)
    check(counts.max() == len(alive), "trailing inactive rows")
    for i, name in enumerate(names):
        n = counts[i]
        # A termination can coincide with the final time limit.
        check(n <= length[i] - 1 and (name in failed or n == length[i] - 1),
              f"unexpected duration for {name}")
        check(np.array_equal(frames[:n, i], start[i] + np.arange(n)),
              f"wrong reference frames for {name}")


def evaluate(log, rollout):
    import numpy as np
    raw = log.read_text(errors="replace")
    matches = []
    for i, char in enumerate(raw):
        if char != "{":
            continue
        try:
            item, _ = json.JSONDecoder().raw_decode(raw[i:])
        except ValueError:
            continue
        if isinstance(item, dict) and {"norm_return", "n_failed"} <= item.keys():
            matches.append(item)
    check(len(matches) == 1, "expected exactly one ms-eval summary")
    res = matches[0]
    with np.load(rollout, allow_pickle=False) as data:
        names = data["names"].tolist()
        check(isinstance(res["failed"], list) and all(isinstance(x, str) for x in res["failed"]),
              "invalid failed clip names")
        check(len(names) == len(set(names)) == 108, "expected 108 unique evaluation clips")
        check(names == expected_names(), "wrong clips or order for pinned KIT test list")
        check(abs(float(data["fps"].item()) - 100) < 0.01, "expected 100 Hz")
        act, q = data["act"], data["qpos"]
        check(act.ndim == 3 and act.shape[1:] == (108, 354), "expected [time,108,354]")
        alive = data["alive"]
        check(len(act) > 0 and alive.shape == act.shape[:2] and alive.dtype.kind == "b"
              and alive[0].all() and not (alive[1:] & ~alive[:-1]).any(), "bad episode masks")
        check(q.ndim == 3 and q.shape[-1] >= 7 and q.shape[:2] == act.shape[:2] and np.isfinite(q).all()
              and np.isfinite(act).all(), "invalid rollout")
        check_timeline(data, names, set(res["failed"]), alive)
    score, failures = float(res["norm_return"]), res["n_failed"]
    check(len(res["failed"]) == len(set(res["failed"])) == failures
          and set(res["failed"]) <= set(names), "failure list mismatch")
    check(type(failures) is int and 0 <= failures <= 2
          and math.isfinite(score) and abs(score - 0.903) <= 0.02,
          f"outside provisional regression band: return={score}, failed={failures}")
    return dict(norm_return=score, n_failed=failures, clips=108, fps=100)


def smoke(log):
    with log.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    steps = [int(r["iteration"]) for r in rows]
    check(steps == list(range(50, 601, 50)), "expected one W0 run with logs every 50 iterations")
    active = [r for r in rows if int(r["iteration"]) > 500]
    check(active and int(active[-1]["iteration"]) >= 600, "no complete post-warmup smoke run")
    check(all(float(r["nonfinite"]) == 0 for r in rows), "nonfinite updates")
    check(all(math.isfinite(float(r["wm_loss"])) for r in rows), "nonfinite wm_loss")
    for row in active:
        for key in ("pi_loss", "v_loss", "pi_gradnorm", "sim_rew", "imag_rew"):
            check(math.isfinite(float(row[key])), f"nonfinite {key}")
    check(any(float(r["pi_gradnorm"]) > 0 for r in active), "no actor gradient")
    return dict(iteration=int(active[-1]["iteration"]), actor_gradient=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("lists", "assets", "eval", "smoke"))
    p.add_argument("paths", nargs="*", type=Path)
    args = p.parse_args()
    if len(args.paths) != {"lists": 0, "assets": 0, "eval": 2, "smoke": 1}[args.stage]:
        p.error("lists/assets: no arguments, eval: LOG NPZ, smoke: TRAIN_CSV")
    try:
        result = {"lists": manifest_report, "assets": assets,
                  "eval": evaluate, "smoke": smoke}[args.stage](*args.paths)
        print(json.dumps({"stage": args.stage, "pass": True, **result}))
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.CalledProcessError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        sys.exit(1)
