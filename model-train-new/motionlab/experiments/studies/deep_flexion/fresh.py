"""Matched, checkpoint-free policy fits. Never read an archived actor here."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from motionlab.data.examples import admitted
from motionlab.data.artifacts import sha
from motionlab.data.feedback import augment
from motionlab.experiments.workspace import workdir, MIB
from motionlab.training.conditional_bc import clone_family, assign_response
from motionlab.tasks.squat_progress import BLOCK, PERIOD
from .anatomy import assemble, source
from .calibration import check_body
from .closure import grade
from .family import collect_sources
from .identify import identify
from .technique import ARCH, Technique, training_features

FOLDERS = "axes local lower upper mixed-425 mixed-450 mixed-475".split()
ANCHORS = [
    ("bank", ["visits", "visits-wide", "mix2"]),
    ("bank-425", ["group-425"]),
    ("bank-475", ["group-475"]),
]


def config(folder):
    return json.loads((folder / "config.json").read_text())


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


@dataclass
class Teachers:
    model: object
    samples: list
    units: np.ndarray
    gate: object
    variation: np.ndarray
    info: dict
    bases: list
    demos: list


def teachers(root, archive):
    f = root / "return-a"
    params = config(f)
    body = assemble(source(archive))
    check_body(body, params["fingerprint"], archive)
    summary = json.loads((f / "summary.json").read_text())
    key = sha(f / "movement.npz")
    if sha(archive) != params["measurements"] or summary["candidate"] != key:
        raise ValueError("Changed reference body or trace")
    with np.load(f / "movement.npz", allow_pickle=False) as stream:
        trial = dict(stream)
    if not grade(body, trial, params["goal"])["atg_contact"]:
        raise ValueError("Source has no qualified full squat")
    meta = dict(
        goal=params["goal"],
        block=BLOCK,
        period=PERIOD,
        condition={k: params[k] for k in ("width", "pitch", "shape")},
        inputs=dict(
            data=key, physics=params["fingerprint"], measurements=params["measurements"]
        ),
    )
    first = admitted(body, trial, meta["goal"], BLOCK)
    data, tags, _, hist = collect_sources(meta, [root / f for f in FOLDERS], first)
    descriptors = [config(Path(entry["folder"])) for entry in hist]
    sources = [key] + [entry.get("source", entry["donor"]) for entry in descriptors]
    labels = list(dict.fromkeys(sources))
    samples, units, gate, variation = training_features(data, sources, factorial=True)
    bases = []
    for label, (bank, _) in zip(labels, ANCHORS, strict=True):
        settings = config(root / bank)
        path = root / bank / "impulses.npz"
        tag = (
            str(int(bank.split("-")[1]) if "-" in bank else params["width"]) + "-1-1-1"
        )
        _, states, u = data[tags.index(tag)]
        if (
            settings["trace"] != label
            or sha(path) != settings["samples"]
            or digest(states[0]) != settings["initial"]
            or digest(np.repeat(u, BLOCK, axis=0)[:PERIOD]) != settings["actions"]
            or settings["physics"] != params["fingerprint"]
        ):
            raise ValueError(f"Unmatched response basis for {bank}")
        with np.load(path, allow_pickle=False) as stream:
            bases.append(stream["Z"])
    meta.update(
        conditions=tags,
        examples=hist,
        sources=labels,
        body_features="factorial",
        training_sources=sources,
        banks=[config(root / b)["samples"] for b, _ in ANCHORS],
    )
    return Teachers(body, samples, units, gate, variation, meta, bases, data)


def archive_gains(root, info, *, workers=1, device=None, supplemental=None):
    from motionlab.infra.preparation import prepared

    # cuSOLVER's lazy driver initialization must not race across loader threads.
    if device is not None and torch.device(device).type == "cuda":
        torch.linalg.eigh(torch.eye(2, device=device, dtype=torch.float64))
    register = {r["case"]: r["sha"] for r in info["examples"]}

    def build(desc):
        bank, visits = desc
        base = config(root / bank)
        with np.load(root / bank / "impulses.npz", allow_pickle=False) as f:
            train = {name: f[name] for name in ("X", "Y", "B")}
        n = train["X"].shape[1]
        logs = []
        for visit in visits:
            cfg = config(root / visit)
            if (
                sha(root / visit / "branches.npz") != cfg["data"]
                or cfg["physics"] != base["physics"]
            ):
                raise ValueError("Source physical samples changed")
            if "register" in cfg and (
                any(tag not in info["conditions"] for tag in cfg["register"])
                or any(
                    register[tag] != h
                    for tag, h in zip(cfg["register"][1:], cfg["examples"], strict=True)
                )
            ):
                raise ValueError("Unregistered training subject")
            train, _ = augment(train, base, root / visit, False, True)
            logs.append(
                dict(
                    name=visit,
                    data=cfg["data"],
                    active=cfg["active"],
                    steps=cfg["steps"],
                )
            )
        if supplemental is None:
            gain, rec = identify(train, n, "uncertainty", device=device)
        else:
            gain, rec = supplemental(bank, train, n)
        return gain, dict(bank=bank, visits=logs, regression=rec)

    gains, metadata = zip(*prepared(ANCHORS, build, workers))
    return list(gains), list(metadata)


def fit_new(data, device, seed):
    model, cfg, codes = clone_family(
        data.model,
        data.samples,
        data.bases[0],
        PERIOD,
        BLOCK,
        data.info["goal"],
        data.units,
        data.variation,
        device=device,
        seed=seed,
    )
    cfg.update(
        **data.info,
        architecture=ARCH,
        initialization="supervised-from-scratch",
        seed=seed,
    )
    return model, cfg, codes


def policy_record(actor, meta):
    record = dict(meta, gate=actor.gate.state_dict(), state=actor.net.state_dict())
    if actor.attributes is not None:
        record["attributes"] = actor.attributes.state_dict()
    return record


def validate(record):
    actor, _ = Technique.restore(dict(record))
    if not all(torch.isfinite(p).all() for p in actor.state_dict().values()):
        raise ValueError("Nonfinite policy")


def save(run, name, record):
    # Context rank varies with the amount of independent supervision. Refuse
    # an oversized model before writing without relaxing any disk guard.
    groups = [record.get(k, {}) for k in ("state", "gate", "attributes")]
    payload = sum(
        x.numel() * x.element_size() for data in groups for x in data.values()
    )
    bound = max(256 * MIB, payload + 4 * MIB)
    if bound > 640 * MIB:
        raise ValueError("Model exceeds the per-artifact budget")

    def verify(path):
        validate(torch.load(path, map_location="cpu", weights_only=True))

    return run.disk.publish(
        name, bound, lambda f: torch.save(record, f), validate=verify
    )


def bench(data, devices, seed):
    pairs = []
    first = None
    for device in devices:
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        net, cfg, codes = fit_new(data, device, seed)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        avg = time.perf_counter() - start
        info = dict(
            device=device, seconds=avg, fit_max=cfg["fit_max"], rank=cfg["rank"]
        )
        with torch.no_grad():
            c, s, u = (
                torch.as_tensor(np.stack(y), device=device)
                for y in zip(*data.samples, strict=True)
            )
            code = net.encode(c)
            h = None
            outputs = []
            for row in s.transpose(0, 1):
                v, h = net(row, code, h)
                outputs.append(v)
            pred = torch.stack(outputs, dim=1).cpu()
        if first is None:
            first = pred
        info.update(
            max_excitation_diff=float((pred - first).abs().max()),
            max_error=float((pred - u.cpu()).abs().max()),
        )
        print(info, flush=True)
        pairs.append(info)
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "archive", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--bench", nargs="+")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--profile-gains", action="store_true")
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    torch.set_num_threads(1)
    with workdir(a.out, peak=512 * MIB) as run:
        now = time.perf_counter()
        data = teachers(a.inputs, a.archive)
        stats = dict(teachers=len(data.samples), load_s=time.perf_counter() - now)
        print(stats, flush=True)
        if a.profile_gains:
            first = None
            stats["gain_profiles"] = []
            for workers, device in [
                (1, None),
                (3, "cpu"),
                (3, a.device),
                (3, a.device),
            ]:
                t = time.perf_counter()
                gains, log = archive_gains(
                    a.inputs, data.info, workers=workers, device=device
                )
                if first is None:
                    first = np.stack(gains)
                info = dict(
                    workers=workers,
                    device=device,
                    seconds=time.perf_counter() - t,
                    max_error=float(np.max(abs(first - np.stack(gains)))),
                )
                print(info, flush=True)
                stats["gain_profiles"].append(info)
        elif a.bench:
            stats["fits"] = bench(data, a.bench, a.seed)
        else:
            t = time.perf_counter()
            net, cfg, codes = fit_new(data, a.device, a.seed)
            actor = Technique(net, data.gate.to(a.device))
            stats.update(BC_s=time.perf_counter() - t, fit_max=cfg["fit_max"])
            shape = (
                len(codes),
                data.bases[0].shape[-1],
                net.body.response.shape[1] // data.bases[0].shape[-1],
            )
            assign_response(net, codes, data.bases, [np.zeros(shape)] * len(data.bases))
            stats["A"] = save(run, "bc.pt", policy_record(actor, cfg))
            t = time.perf_counter()
            gains, log = archive_gains(a.inputs, cfg, workers=3, device="cpu")
            assign_response(net, codes, data.bases, gains)
            cfg.update(identification=log, base=stats["A"])
            stats["feedback_s"] = time.perf_counter() - t
            stats["B0"] = save(run, "response.pt", policy_record(actor, cfg))
        stats.update(elapsed_s=time.perf_counter() - now)
        run.json("timing.json", stats)
        print(stats, flush=True)


if __name__ == "__main__":
    main()
