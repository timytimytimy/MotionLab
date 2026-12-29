"""Physical cohort data for the high-flexion research body. No benchmark overrides."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from motionlab.body.anatomy import key
from motionlab.body.resets import load_starts
from motionlab.body.subjects import Shape
from motionlab.data.artifacts import write_csv, store, sha
from motionlab.data.examples import admitted
from motionlab.evaluation.metrics import result
from motionlab.evaluation.validation import evaluate
from motionlab.training.trajectory_batch import Bundle
from .anatomy import source, assemble, fingerprint
from .cohort import groups, partition, protocol, TRAIN
from .motion import anatomy_metrics


def pool(web, archive, cache, choices, pitch, *, workers=1):
    from motionlab.infra.preparation import prepared

    data = source(archive)
    models = []
    states = []
    tags = []
    conditions = []

    def prepare_shape(pair):
        shape, widths = pair
        m = assemble(data, shape)
        x, c = load_starts(
            m, web, widths, shape, "cpu", torch.float64, cache, pitch=pitch
        )
        return shape, widths, m, x.numpy(), c.numpy()

    for shape, widths, m, x, c in prepared(choices, prepare_shape, workers):
        for w, initial, measure in zip(widths, x, c, strict=True):
            tags.append(key(w, shape))
            models.append(m)
            states.append(initial)
            conditions.append(measure)
    if len(set(tags)) != len(tags):
        raise ValueError("Repeated conditions")
    return models, np.array(states), tags, np.array(conditions)


def prepare(web, archive, probes, choices):
    desc = json.loads((probes / "summary.json").read_text())
    cfg = desc["cfg"]
    if (
        cfg["measurements"] != sha(archive)
        or desc["sha"] != sha(probes / "responses.npz")
        or fingerprint(assemble(source(archive), Shape(*cfg["shape"]))) != desc["body"]
        or sha(probes / "splits.json") != desc["partition"]
        or json.loads((probes / "splits.json").read_text()) != partition(cfg["width"])
    ):
        raise ValueError("Changed probe body, teacher, data or partition")
    with np.load(probes / "responses.npz", allow_pickle=False) as f:
        ref = dict(f)
    actors = pool(web, archive, probes.parent / "resets", choices, cfg["pitch"])
    return desc, ref, actors


def review(m, x, tape, goal, tick):
    r = evaluate(
        dict(initial=x, period=len(tape)), lambda d, s, i: tape[i], 1, m, max_steps=tick
    )
    grade = anatomy_metrics(m, r, result(m, r, goal))
    if grade["success"] and not grade["atg_contact"]:
        grade["first_failure"] = "未达双侧腿部接触"
    grade.setdefault("nearest_joint", "")
    return grade, r


def generate(a):
    began = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=False)
    root = a.probes
    cfg = json.loads((root / "summary.json").read_text())["cfg"]
    study_width = cfg["width"]
    if a.base_probes is not None:
        study = json.loads((a.base_probes / "summary.json").read_text())
        center = study["cfg"]
        if (
            any(cfg[k] != center[k] for k in ("pitch", "measurements", "goal"))
            or fingerprint(assemble(source(a.archive), Shape(*center["shape"])))
            != study["body"]
            or sha(a.base_probes / "responses.npz") != study["sha"]
        ):
            raise ValueError("Donors must use a common body, task and orientation")
        study_width = center["width"]
        registered = protocol(study_width)
        if key(cfg["width"], Shape(*cfg["shape"])) not in sum(
            (registered[n] for n in TRAIN), []
        ):
            raise ValueError("Alternative donor is not part of the training fold")
    choices = groups(a.design, study_width)
    donor = key(cfg["width"], Shape(*cfg["shape"]))
    if a.same_width:
        choices = [
            (body, [cfg["width"]])
            for body, widths in choices
            if cfg["width"] in widths and key(cfg["width"], body) != donor
        ]
        if not choices:
            raise ValueError("No training conditions in this width stratum")
    desc, ref, (models, states, tags, _) = prepare(a.web, a.archive, root, choices)
    registered = protocol(study_width)
    if a.design not in TRAIN:
        raise ValueError("Only training cases may have demonstrations")
    store(a.out / "protocol.json", registered)
    if a.design in registered:
        expected = registered[a.design]
        if a.same_width:
            expected = [
                name
                for name in expected
                if name != donor and int(name.split("-")[0]) == cfg["width"]
            ]
        if tags != expected:
            raise ValueError("Not a training partition")
    elif set(tags).intersection(sum(registered.values(), [])):
        raise ValueError("Extension overlaps a reserved case")
    info = dict(
        probes=desc["sha"],
        donor=study["teacher"] if a.base_probes else desc["teacher"],
        source=desc["teacher"],
        source_width=cfg["width"],
        same_width=a.same_width,
        cases=tags,
        goal=cfg["goal"],
        pitch=cfg["pitch"],
        horizon=a.horizon,
        iterations=a.iterations,
        threads=a.threads,
    )
    if a.base_probes:
        source_name = key(cfg["width"], Shape(*cfg["shape"]))
        if source_name in tags:
            raise ValueError("Duplicate training anchor")
        info["cases"] = tags + [source_name]
    store(a.out / "config.json", info)
    task = Bundle(models[0], ref, a.horizon, goal=cfg["goal"])
    if a.align:
        from .alignment import offsets

        opt = cfg.get("alignment")
        if opt is None:
            # Earlier probe documents recorded non-default geometry only in the CLI.
            import shlex

            args = shlex.split(cfg["command"])

            def arg(flag, default):
                return float(args[args.index(flag) + 1]) if flag in args else default

            opt = dict(
                compression=arg("--compression", 3.0),
                reserve=arg("--reserve", 1.5),
                drift=arg("--drift", 16.0),
                spine=arg("--spine", 14.0),
                balance=arg("--balance", 1.6),
                minimum_head=arg("--head", 0.0),
            )
        task.adaptation = offsets(
            a.web,
            assemble(source(a.archive), Shape(*cfg["shape"])),
            cfg,
            task,
            models,
            states,
            opt,
        )
        info["alignment"] = opt
        store(a.out / "config.json", info)
    if a.center:
        # Aim at the middle of the predeclared scoring interval during data
        # generation. No scoring threshold or dynamics change. Preserve the
        # measured velocity/position relationship in this learning target.
        values = task.ref["values"]
        com_z = task.c + 2
        depth = values[0, com_z] - values[:, com_z]
        if depth.max() <= 0:
            raise ValueError("No descending motion")
        rise = (depth.max() - 0.001 * (cfg["goal"] + 2.5)) * np.clip(
            depth / depth.max(), 0.0, 1.0
        ) ** 4
        if task.adaptation is not None:
            task.adaptation[:, :, com_z] += rise
            task.adaptation[:, :, com_z + 3] += np.gradient(
                rise, 0.01 * np.r_[0, np.cumsum(ref["ticks"])]
            )
        else:
            # Copy so the physical probe archive and its initial offsets are unchanged.
            task.ref = ref.copy()
            task.ref["values"] = values.copy()
            task.ref["values"][:, com_z] += rise
            task.ref["values"][:, com_z + 3] += np.gradient(
                rise, 0.01 * np.r_[0, np.cumsum(ref["ticks"])]
            )
            task.ref["values"][0] = values[0]
        info.update(center_mm=cfg["goal"] + 2.5, shift_mm=float(rise.max() * 1000.0))
        store(a.out / "config.json", info)
    with (a.out / "curve.jsonl").open("x") as stream:

        def report(i, steps, ok, prefix, y, y0):
            drop = 1000 * (y0[:, task.c + 2] - y[:, task.c + 2])
            event = dict(
                i=i,
                active=int(ok.sum()),
                elapsed=time.perf_counter() - began,
                steps=steps,
                depth_mm=drop.round(3).tolist(),
            )
            print(json.dumps(event), file=stream, flush=True)
            if i % 10 == 0 or i == 115:
                print(i, event["active"], round(event["elapsed"], 1), flush=True)

        controls, steps, prefix = task.learn(
            models, states, a.threads, a.iterations, 0.5, 12.0, report
        )
    fitted = time.perf_counter()
    rows = []
    checks = 0
    if a.base_probes:
        one, x, tag, _ = pool(
            a.web,
            a.archive,
            root.parent / "resets",
            [(Shape(*cfg["shape"]), [cfg["width"]])],
            cfg["pitch"],
        )
        if tag != [source_name]:
            raise ValueError("Incorrect source body")
        models += one
        tags += tag
        states = np.concatenate((states, x))
        controls = np.concatenate((controls, ref["u"][None]))
        prefix = np.append(prefix, int(ref["ticks"].sum()))
    for i, (m, x, tag) in enumerate(zip(models, states, tags, strict=True)):
        u = np.repeat(controls[i], ref["ticks"], axis=0)
        grade, roll = review(m, x, u, cfg["goal"], int(min(len(u), prefix[i] + 1)))
        checks += len(roll["u"]) * 5
        checksum = ""
        if grade["atg_contact"]:
            c, observed, actions = admitted(m, roll, cfg["goal"], 4)
            demo = a.out / (tag + ".npz")
            np.savez_compressed(demo, condition=c, states=observed, control=actions)
            checksum = sha(demo)
        print(
            tag,
            grade["atg_contact"],
            round(grade["physical_prefix_peak_mm"], 2),
            grade["uninterrupted_ticks"],
            grade["first_failure"],
            grade["nearest_joint"],
            flush=True,
        )
        rows.append(dict(case=tag, physics=fingerprint(m), data=checksum, **grade))
    fields = dict.fromkeys(k for row in rows for k in row)
    write_csv(a.out / "evaluation.csv", [fields | row for row in rows])
    record = dict(
        accepted=sum(r["atg_contact"] for r in rows),
        cases=len(rows),
        steps=steps,
        review_steps=checks,
        search_s=fitted - began,
        review_s=time.perf_counter() - fitted,
    )
    store(a.out / "summary.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("web", "archive", "probes", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--design", choices=TRAIN, default="axes")
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--base-probes", type=Path)
    p.add_argument("--same-width", action="store_true")
    p.add_argument("--align", action="store_true")
    p.add_argument("--center", action="store_true")
    generate(p.parse_args())
