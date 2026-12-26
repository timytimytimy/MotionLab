"""MotionLab W0 checks. Run inside the pinned muscle-supermimic checkout."""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REV = "d629c12fa18fafaa53cce051408e44c922f56bd7"
BASE = Path("data/musclemimic")
CKPT = Path("weights/myofullbody/kit_n4096_euler_sgc100/model_016000.pt")
TASK = "Mjlab-SuperMimic-Flat-MyoFullBody"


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
    from w0_intake import SHA, audit

    receipt = audit(CKPT)
    check(receipt["inventory_complete"], "KIT missing or differs from pinned release")
    return dict(revision=receipt["revision"], files=receipt["present"],
                tree_sha256=receipt["tree_sha256"], local_checkpoint_sha256=SHA)


def upstream_tests(report):
    """A green pytest exit can include an entirely skipped MyoFullBody suite."""
    cases = list(ET.parse(report).iter("testcase"))
    check(all(c.find("failure") is None and c.find("error") is None for c in cases),
          "upstream test failures")
    suffix = f"[{TASK}]"
    target = [c for c in cases if c.get("classname", "").split(".")[-1] == "test_env"
              and c.get("name", "").endswith(suffix)]
    names = {c.get("name").removesuffix(suffix) for c in target}
    check(len(names) == len(target) == 10 and all(c.find("skipped") is None for c in target)
          and {"test_sim_matches_analytic_heads", "test_runner_learns_and_round_trips"} <= names,
          "missing or skipped pinned MyoFullBody tests")
    skipped = sum(c.find("skipped") is not None for c in cases)
    return dict(passed=len(cases) - skipped, skipped=skipped, myofullbody=len(target))


def check_timeline(data, names, failed, alive):
    """Pinned ms-eval records the state BEFORE each step, including the last transition."""
    import numpy as np
    start, length, frames = data["clip_start"], data["clip_len"], data["f"]
    check(all(a.dtype.kind == "i" for a in (start, length, frames))
          and start.shape == length.shape == (len(names),) and frames.shape == alive.shape,
          "invalid clip index arrays")
    ref = data["ref_qpos"]
    check(ref.ndim == 2 and ref.shape[1] == 89 and np.isfinite(ref).all()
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


def evaluate(log, rollout, *, pretrained=True):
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
        check(q.ndim == 3 and q.shape[-1] == 89
              and q.shape[:2] == act.shape[:2] and np.isfinite(q).all()
              and np.isfinite(act).all() and act.min() >= 0 and act.max() <= 1,
              "invalid rollout")
        check_timeline(data, names, set(res["failed"]), alive)
    score, failures = float(res["norm_return"]), res["n_failed"]
    check(len(res["failed"]) == len(set(res["failed"])) == failures
          and set(res["failed"]) <= set(names), "failure list mismatch")
    check(type(failures) is int and math.isfinite(score), "invalid evaluation summary")
    if pretrained:
        check(0 <= failures <= 2 and abs(score - 0.903) <= 0.02,
              f"outside provisional regression band: return={score}, failed={failures}")
    return dict(norm_return=score, n_failed=failures, clips=108, fps=100,
                steps=int(alive.sum()), qpos=89, activations=354)


def reload_policy(log, rollout):
    """Require the same complete recording for the new 600-iteration actor."""
    return evaluate(log, rollout, pretrained=False)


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
    stages = {"lists": manifest_report, "assets": assets, "tests": upstream_tests,
              "eval": evaluate, "smoke": smoke, "reload": reload_policy}
    p.add_argument("stage", choices=stages)
    p.add_argument("paths", nargs="*", type=Path)
    args = p.parse_args()
    if len(args.paths) != {"lists": 0, "assets": 0, "tests": 1, "eval": 2,
                           "smoke": 1, "reload": 2}[args.stage]:
        p.error("lists/assets: no arguments, tests: XML, eval/reload: LOG NPZ, smoke: TRAIN_CSV")
    try:
        result = stages[args.stage](*args.paths)
        print(json.dumps({"stage": args.stage, "pass": True, **result}))
    except (OSError, ValueError, KeyError, TypeError, IndexError, ET.ParseError,
            subprocess.CalledProcessError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        sys.exit(1)
