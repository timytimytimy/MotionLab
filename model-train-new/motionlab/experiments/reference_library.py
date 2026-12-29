"""Build, resume or expand a quality-screened library. No policy optimization."""

from collections import Counter, deque
from functools import lru_cache
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from motionlab.body.high_flexion import tracking_body, source, fingerprint
from motionlab.body.physics import mj
from motionlab.body.subjects import Shape
from motionlab.data.clip_store import (
    SCHEMA,
    encode,
    save_json,
    save_trial,
    validate,
    recover,
)
from motionlab.data.demonstration import produce
from motionlab.data.reference_plan import proposal
from motionlab.evaluation.atg_preview import TRACK
from motionlab.evaluation.reference_quality import measure
from motionlab.infra.storage import GiB, Budget, exclusive, digest, safe_file
from motionlab.infra.workers import bounded_map

ROOT = Path(__file__).resolve().parents[2]


def arguments(p):
    p.add_argument("out", type=Path)
    p.add_argument(
        "--validation",
        type=Path,
        help="Fixed development panel, excludes all failed conditions without retry",
    )
    p.add_argument(
        "--base",
        type=Path,
        help="Original library for independent panel overlap checks",
    )
    p.add_argument("--config", type=Path, default=ROOT / "configs/squat-library.json")
    p.add_argument("--web", type=Path, default=Path("runs/web-source"))
    p.add_argument(
        "--donor", type=Path, default=Path("runs/experiments/65/donor/knee.npz")
    )
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--attempts", type=int, default=6)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit-gib", type=float, default=4.0)


@lru_cache(maxsize=2)
def model(donor, shape):
    m = tracking_body(source(donor), Shape(*shape))
    return m, fingerprint(m)


def fit(job):
    case, web, donor = job
    t0 = perf_counter()
    m, identity = model(donor, tuple(case["shape"]))
    record = dict(
        schema=SCHEMA, case=case, physics=identity, actuators=m.nu, reference_only=True
    )
    stamp = perf_counter()
    values = None
    try:
        info, path, start = produce(m, web, case)
        built = perf_counter()
        trace, row, reasons = measure(m, path, start, case)
        record.update(
            web=info, metrics=row, fit_s=built - stamp, check_s=perf_counter() - built
        )
        if not reasons:
            values = {**path, **trace}
    except (ValueError, np.linalg.LinAlgError) as error:
        reasons = [str(error).splitlines()[0][:180]]
    except subprocess.CalledProcessError as error:
        if error.returncode != 1:
            raise
        reasons = ["Web geometry rejected request"]
    if fingerprint(m) != identity:
        raise RuntimeError("Fitting changed the simulator")
    record.update(reasons=reasons, worker_s=perf_counter() - t0)
    return record, values


def identity(opts, plan):
    import scipy
    import clarabel

    files = {"web/" + n: opts.web / n for n in ("web-40.npz", "web-60.npz")}
    files["donor"] = opts.donor
    for key in (
        "src/motions/squat/geometry.js",
        "src/families/lower-body/support.js",
        "src/kinematics/two-link.js",
        "src/biomechanics/human/physical.js",
        "assets/body.json",
    ):
        files[key] = ROOT.parent / key
    for rel in (
        "body/high_flexion.py",
        "body/spine.py",
        "body/physics.py",
        "body/subjects.py",
        "data/atg_reference.py",
        "data/web_squat.mjs",
        "data/reference.py",
        "data/neutral_squat.py",
        "data/effort.py",
        "data/demonstration.py",
        "data/reference_plan.py",
        "evaluation/atg_preview.py",
        "evaluation/reference_quality.py",
        "tasks/reference_quality.py",
        "tasks/atg_preview.py",
    ):
        files[rel] = ROOT / "motionlab" / rel
    return dict(
        schema=SCHEMA,
        plan=plan,
        mujoco=mj.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        clarabel=clarabel.__version__,
        hashes={k: digest(p) for k, p in files.items()},
        markers=list(TRACK),
        dt_s=0.002,
        decision_s=0.04,
        axes="forward left up",
    )


def development(cfg, slot, attempt):
    from motionlab.data.reference_plan import partition

    c = cfg["fixed"][slot]
    if attempt or partition(cfg, c["width"], c["toe"]) != "development":
        raise ValueError("Invalid independent validation case")
    return dict(
        slot=slot,
        attempt=0,
        subject=slot,
        split="development",
        requested="deep",
        arms="reach",
        clock_cs=[184, 32, 184],
        rise=2.5,
        **c,
    )


def generate(opts):
    if not (
        0 < opts.count <= 1000000
        and 0 < opts.attempts <= 999
        and opts.workers > 0
        and opts.limit_gib > 0
    ):
        raise ValueError("Invalid batch size or disk budget")
    start = perf_counter()
    cfg = json.loads(opts.config.read_text())
    builder = proposal
    if opts.validation:
        from motionlab.data.clip_store import catalogue

        if not opts.base:
            raise ValueError("Specify the training library for an independent panel")
        prior = catalogue(opts.base)
        base_recipe = json.loads((opts.base / "recipe.json").read_text())
        if base_recipe != identity(opts, cfg):
            raise ValueError(
                "Validation must use the original library's partition and physics"
            )
        cfg["fixed"] = json.loads(opts.validation.read_text())["cases"]
        if not 0 < len(cfg["fixed"]) <= 1000000:
            raise ValueError("Invalid validation panel size")
        cfg["base_digest"] = digest(opts.base / "catalogue.json")
        builder = development
        opts.count = len(cfg["fixed"])
        opts.attempts = 1
        from motionlab.data.reference_plan import band

        reserved = {
            band(x["case"]["width"], x["case"]["toe"])
            for x in prior
            if x["case"]["split"] != "development"
        }
        shapes = {tuple(x["case"]["shape"]) for x in prior}
        for slot in range(opts.count):
            case = builder(cfg, slot, 0)
            if band(case["width"], case["toe"]) in reserved:
                raise ValueError("Footprint in training or test partition")
            if tuple(case["shape"]) in shapes:
                raise ValueError("Body already present in original library")
            shapes.add(tuple(case["shape"]))
    elif opts.base:
        raise ValueError("--base requires --validation")
    recipe = identity(opts, cfg)
    source(opts.donor)
    root = opts.out.absolute()
    root.mkdir(parents=True, exist_ok=opts.resume)
    disk = Budget(root, limit=int(opts.limit_gib * GiB))
    with exclusive(root / ".owner.lock", wait=False):
        index = root / "recipe.json"
        if opts.resume:
            safe_file(index)
            if index.read_bytes() != encode(recipe):
                raise ValueError(
                    "Changed assets or pipeline. Use a new dataset version."
                )
        else:
            save_json(disk, index.name, recipe)
        accepted, failed, attempts = recover(root, cfg, builder)
        if attempts and max(attempts) >= opts.count:
            raise ValueError("Cannot shrink a cumulative library")
        have = {x["case"]["slot"] for x in accepted}
        queue = deque()

        def schedule(slot):
            if slot not in have and attempts[slot] < opts.attempts:
                case = builder(cfg, slot, attempts[slot])
                queue.append((case, opts.web, opts.donor))

        for slot in range(opts.count):
            schedule(slot)
        if queue:
            disk.check(12 << 20)
        old = len(have)

        def snapshot():
            validate(accepted)
            ordered = sorted(accepted, key=lambda x: x["case"]["slot"])
            report = dict(
                schema=SCHEMA,
                target=opts.count,
                complete=len(have) == opts.count,
                recipe_sha256=digest(index),
                records=ordered,
                excluded=len(failed),
                reasons=dict(Counter(r for f in failed for r in f["reasons"])),
                splits=dict(Counter(r["case"]["split"] for r in ordered)),
                achieved=dict(Counter(r["metrics"]["achieved"] for r in ordered)),
                pending=sorted(set(range(opts.count)) - have),
            )
            if opts.validation:
                screened = {r["case"]["slot"] for r in failed}
                report.update(
                    screened_out=sorted(screened),
                    usage="development",
                    complete=len(attempts) == opts.count,
                    pending=sorted(set(range(opts.count)) - have - screened),
                )
            save_json(disk, "catalogue.json", report, replace=True)

        snapshot()
        for record, arrays in bounded_map(fit, queue, opts.workers):
            c = record["case"]
            slot = c["slot"]
            if c["attempt"] != attempts[slot]:
                raise RuntimeError("Duplicate trial")
            result = save_trial(disk, record, arrays)
            attempts[slot] += 1
            if result is not None:
                accepted.append(result)
                have.add(slot)
                status = result["metrics"]["achieved"]
            else:
                failed.append(record)
                schedule(slot)
                status = " / ".join(record["reasons"])
            print(
                f"{len(have)}/{opts.count} slot={slot} try={attempts[slot]} {status} {record['worker_s']:.2f}s",
                flush=True,
            )
            if len(accepted) % 10 == 0 and result is not None:
                snapshot()
        snapshot()
        print(
            f"accepted={len(have)} existing={old} excluded={len(failed)} elapsed={perf_counter()-start:.2f}s",
            flush=True,
        )
        return 0 if (len(have) == opts.count or (opts.validation and have)) else 2
