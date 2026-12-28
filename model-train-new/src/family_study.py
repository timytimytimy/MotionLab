"""One-repetition training and from-standing evaluation across physiques.

Each directory represents one condition. Parallel jobs can independently
generate full examples. One learner consumes their verified results. Validation
loads only the checkpoint and initial states, never the training rollouts.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from conditioned_motor import FamilyMotor, admitted, fit, measurements
from deep_audit import cycles, replay, write_csv
from deep_evaluate import motor_noise
from deep_feedback import MotorNet, collect, simulate
from deep_reference import make_reference
from deep_search import train
from demonstrations import stand_state
from physics import independent, mj
from subjects import Shape, build, standing


def store(path, data):
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            default=lambda n: n.item(),
            allow_nan=False,
        )
        + "\n"
    )


def key(width, shape):
    return "-".join(f"{v:g}" for v in (width, *shape.values()))


def provenance(m):
    digest = hashlib.sha256()
    for name in (
        "body_pos",
        "body_mass",
        "body_ipos",
        "body_inertia",
        "body_iquat",
        "site_pos",
        "geom_pos",
        "geom_size",
        "geom_friction",
        "eq_data",
        "jnt_range",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_lengthrange",
        "actuator_dynprm",
        "actuator_ctrlrange",
        "wrap_prm",
    ):
        digest.update(getattr(m, name).tobytes())
    return digest.hexdigest()


def attach(m, folder, start, shape, width):
    x = stand_state(m, start)
    c = measurements(m, x)
    if abs(c[0] * 1000 - width) > 0.5:
        raise ValueError("Claimed stance does not match heel geometry")
    data = {
        "key": key(width, shape),
        "width": width,
        "shape": list(shape.values()),
        "measure": c.tolist(),
        "mujoco": mj.__version__,
        "physics": provenance(m),
        "mass": m.body_mass.sum(),
        "initial": hashlib.sha256(x.tobytes()).hexdigest(),
    }
    subject = folder / "subject.json"
    if subject.exists():
        old = json.loads(subject.read_text())
        mismatch = [k for k, v in data.items() if old.get(k) != v]
        if mismatch:
            raise ValueError(f"{folder} subject mismatch in {mismatch}")
    else:
        np.savez_compressed(
            folder / "initial.npz", stand=start["stand"], activation=start["activation"]
        )
        store(subject, data)
    return x


def audit(m, x, folder):
    result = replay(m, x, folder, save=True)
    accepted = bool(result["pass"] and result["hips_below_knees"])
    result["admitted"] = int(accepted)
    store(folder / "admission.json", result)
    print(
        folder.name,
        "admitted",
        accepted,
        "depth",
        round(result["physical_prefix_peak_mm"], 3),
        result["first_failure"],
        flush=True,
    )
    return accepted


def subject(folder, cache):
    spec = json.loads((folder / "subject.json").read_text())
    shape = Shape(*spec["shape"])
    if shape not in cache:
        cache[shape] = build(shape)
    m = cache[shape]
    with np.load(folder / "initial.npz", allow_pickle=False) as start:
        x = attach(m, folder, start, shape, spec["width"])
    return m, x, spec


def generate(
    web,
    root,
    widths,
    shape,
    threads=4,
    return_state=False,
    measure=False,
    task="none",
    inward=False,
):
    s = Shape(*shape)
    m = build(s)
    root.mkdir(parents=True, exist_ok=True)
    for width in widths:
        name = key(width, s)
        folder = root / name
        init = root / (name + "-start.npz")
        ref = root / (name + "-ref.npz")
        if folder.exists():
            m, x, info = subject(folder, {s: m})
            cfg = json.loads((folder / "config.json").read_text())
            if (
                info["key"] != name
                or cfg.get("return_state", False) != return_state
                or cfg.get("task", "none") != task
            ):
                raise ValueError("Previous job had another condition or objective")
        else:
            start = standing(m, web, width)
            np.savez_compressed(init, **start)
            reference = make_reference(
                m, start["stand"], web, smooth=True, width=width / 1000
            )
            np.savez_compressed(ref, **reference)
            train(
                init,
                ref,
                folder,
                400,
                61,
                4,
                3,
                2,
                threads,
                0,
                inverse=True,
                shear=True,
                refresh=True,
                spatial=True,
                bounded=True,
                precision=True,
                balance=True,
                band_scale=True,
                geometry=True,
                upper=True,
                subject=m,
                return_state=return_state,
                task=task,
            )
            x = attach(m, folder, start, s, width)
        if audit(m, x, folder) and measure:
            probe(m, x, folder, threads, inward=inward)


def probe(m, x, folder, threads, *, inward=False):
    out = folder / "interior"
    if (out / "config.json").exists():
        cfg = json.loads((out / "config.json").read_text())
        if cfg.get("shifted_ticks") and not inward:
            raise ValueError("This measurement required shifted pairs")
        return
    if out.exists() and not any(out.iterdir()):
        out.rmdir()
    with np.load(folder / "serial.npz", allow_pickle=False) as data:
        run = dict(data)
    admitted(m, run, 400, 4)
    collect(
        m, x, run, 4, 5, 0.001, threads, out, goal=400, interior=True, inward=inward
    )


def visits(
    student,
    examples,
    threads=4,
    lanes=64,
    seed=1239,
    low=0.0001,
    high=0.002,
    inward=False,
):
    """Collect feedback training transitions on each example's own anatomy."""
    from deep_visits import collect_visits

    cache = {}
    for folder in examples:
        m, x, info = subject(folder, cache)
        if not json.loads((folder / "admission.json").read_text())["admitted"]:
            raise ValueError(f"Invalid physical source {info['key']}")
        probe(m, x, folder, threads, inward=inward)
        collect_visits(
            m,
            x,
            folder / "interior",
            student,
            folder / "visits",
            lanes=lanes,
            seed=seed,
            threads=threads,
            low=low,
            high=high,
            family=True,
        )


def learn(
    weights,
    start,
    output,
    examples,
    probes=(),
    seed=7,
    device="cpu",
    adapt_memory=False,
    adapt_response=False,
    hinges=False,
    response_hinges=False,
):
    t0 = time.monotonic()
    m = build()
    with np.load(start, allow_pickle=False) as f:
        x = stand_state(m, f)
    donor, cfg = MotorNet.load(weights)
    if cfg.get("reps", 1) != 1 or cfg["goal"] != 400:
        raise ValueError("Use the single 400 mm donor")
    donor.eval().float().requires_grad_(False)
    base = simulate(m, x, donor, cfg["block"], cfg["period"])
    dataset = [admitted(m, base, 400, cfg["block"])]
    conditions = [key(round(1000 * dataset[0][0][0]), Shape())]
    used = {}
    labels = []
    if not set(probes) <= set(examples):
        raise ValueError("Extra responses must belong to a supervised condition")
    cache = {Shape(): m}
    for folder in examples:
        m, x, info = subject(folder, cache)
        report = json.loads((folder / "admission.json").read_text())
        if not report["admitted"] or info["key"] in conditions:
            raise ValueError(f"Failed or duplicate condition {folder.name}")
        with np.load(folder / "serial.npz", allow_pickle=False) as f:
            data = dict(f)
        if not np.array_equal(data["states"][0], x):
            raise ValueError("Recorded starting condition changed")
        digest = hashlib.sha256(data["u"].tobytes()).hexdigest()
        labels.append(
            {"key": info["key"], "source": digest, "steps": report["training_steps"]}
        )
        if folder in probes:
            used[len(dataset)] = folder / "interior"
        dataset.append(admitted(m, data, 400, cfg["block"]))
        conditions.append(info["key"])
    t1 = time.monotonic()
    policy, meta = fit(
        weights,
        dataset,
        device=device,
        seed=seed,
        impulses=used,
        adapt_memory=adapt_memory,
        adapt_response=adapt_response,
        hinges=hinges,
        response_hinges=response_hinges,
    )
    policy = policy.float().cpu()
    meta.update(
        conditions=conditions,
        labels=labels,
        device=device,
        preparation_s=t1 - t0,
        fit_s=time.monotonic() - t1,
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    torch.save(dict(**meta, state=policy.state_dict()), output)
    store(output.with_suffix(".json"), meta)
    print("trained", len(dataset), "conditions", meta["fit_s"], "seconds", flush=True)


def result(m, run, goal):
    (verdict,) = cycles(m, run, goal)
    verdict["success"] = int(verdict["pass"] and verdict["hips_below_knees"])
    whole = len(run["u"]) == int(run["period"])
    idx = m.jnt_qposadr[independent(m)]
    verdict["end_joint_max_deg"] = (
        np.rad2deg(abs(run["states"][-1, idx] - run["states"][0, idx]).max())
        if whole
        else ""
    )
    verdict["end_horizontal_mm"] = (
        np.linalg.norm(run["metrics"][-1, :2]) if whole else ""
    )
    return verdict


def load_policy(weights):
    record = torch.load(weights, map_location="cpu", weights_only=True)
    if record.get("architecture") == "muscle-ppo-v1":
        from motor_ppo import MusclePolicy

        return MusclePolicy.from_record(record)
    if record.get("architecture") == "family-ppo-v1":
        from family_ppo import FamilyActor

        return FamilyActor.from_record(record)
    if (
        record.get("architecture") != "conditional-muscle-v1"
        or record.get("mujoco") != mj.__version__
    ):
        raise ValueError("Incompatible policy or physics version")
    return FamilyMotor.from_state(record.pop("state")), record


def evaluate(
    weights,
    web,
    output,
    widths,
    shape,
    seeds=(),
    sigma=0.0015,
    flat=False,
    held=False,
    save=False,
    shared_feedback=False,
):
    net, cfg = load_policy(weights)
    net.eval().requires_grad_(False)
    if shared_feedback:
        if not isinstance(net, FamilyMotor) or net.response_context is None or flat:
            raise ValueError(
                "Use a conditioned Student for the shared feedback control"
            )
        net.response_context.zero_()
    return evaluate_set(
        [("", net)],
        cfg,
        web,
        output,
        [(Shape(*shape), widths)],
        seeds,
        sigma,
        flat=flat,
        held=held,
        save=save,
        shared_feedback=shared_feedback,
    )


def compare(
    weights,
    web,
    output,
    actors,
    widths=None,
    shape=(1, 1, 1),
    seeds=(),
    sigma=0.0015,
    held=False,
):
    """Use identical starts and motor errors for the Student and its RL children."""
    from family_ppo import FamilyActor, subject_groups

    base, cfg = FamilyMotor.load(weights)
    base.eval().requires_grad_(False)
    models = [("student", base)]
    for path in actors:
        policy, meta = load_policy(path)
        label = path.parent.name if path.name == "policy.pt" else path.stem
        if not label or any(name == label for name, _ in models):
            raise ValueError("Use distinct actor names")
        if not isinstance(policy, FamilyActor) or any(
            cfg[k] != meta[k] for k in ("period", "goal", "block", "conditions")
        ):
            raise ValueError("Expected children of the same Student")
        verify_parent(base, policy)
        models.append((label, policy.eval().requires_grad_(False)))
    if widths:
        cases = [(Shape(*shape), widths)]
    else:
        if held or Shape(*shape) != Shape():
            raise ValueError("Specify widths for new subjects or a held test")
        cond = cfg["conditions"]
        cases = [
            (s, ww) for s, ww, _ in subject_groups(cond, None, shape, len(cond), True)
        ]
    return evaluate_set(models, cfg, web, output, cases, seeds, sigma, held=held)


def verify_parent(base, policy):
    parent = base.state_dict()
    student = policy.student.state_dict()
    if parent.keys() != student.keys() or any(
        not torch.equal(v, student[k]) for k, v in parent.items()
    ):
        raise ValueError("PPO started from different student weights")


def evaluate_set(
    models,
    cfg,
    web,
    output,
    cases,
    seeds,
    sigma,
    *,
    flat=False,
    held=False,
    save=False,
    shared_feedback=False,
):
    if (
        len(set(seeds)) != len(seeds)
        or any(seed <= 0 for seed in seeds)
        or (seeds and not sigma > 0)
    ):
        raise ValueError(
            "Use unique positive error seeds, distinct from the clean control"
        )
    requested = [key(w, s) for s, ww in cases for w in ww]
    if not requested or len(requested) != len(set(requested)):
        raise ValueError("Duplicate or empty experiment conditions")
    trained = set(cfg["conditions"]).union(cfg.get("rl_conditions", []))
    if held and set(requested).intersection(trained):
        raise ValueError("A test condition appears in training")
    rows = []
    output.parent.mkdir(parents=True, exist_ok=True)
    for s, widths in cases:
        m = build(s)
        for width in widths:
            label = key(width, s)
            start = standing(m, web, width)
            x = stand_state(m, start)
            c = measurements(m, x)
            for level, seed in [(0.0, 0), *((sigma, k) for k in seeds)]:
                err = motor_noise(cfg["period"], m.nu, level, seed)
                baseline = None
                for name, net in models:
                    for active in (True, False) if flat else (True,):
                        policy = net.controller(c, feedback=active)
                        t0 = time.monotonic()
                        trial = simulate(
                            m, x, policy, cfg["block"], cfg["period"], error=err
                        )
                        elapsed = time.monotonic() - t0
                        row = dict(
                            case=label,
                            mm=width,
                            trained=int(label in trained),
                            actual_mm=c[0] * 1000,
                            femur_mm=c[1] * 1000,
                            tibia_mm=c[2] * 1000,
                            lumbar_span_mm=c[3] * 1000,
                            mass=m.body_mass.sum(),
                            sigma=level,
                            noise_seed=seed,
                            feedback=int(active),
                            shared_feedback=int(shared_feedback),
                            seconds=elapsed,
                            **result(m, trial, cfg["goal"]),
                        )
                        if name:
                            if baseline is None:
                                baseline = row["success"]
                            row.update(policy=name, delta=row["success"] - baseline)
                        print(
                            label,
                            level,
                            seed,
                            int(active),
                            row["success"],
                            round(row["physical_prefix_peak_mm"], 3),
                            row["uninterrupted_ticks"],
                            row["first_failure"],
                            name,
                            flush=True,
                        )
                        rows.append(row)
                        if save and seed == 0 and active:
                            np.savez_compressed(
                                output.with_name(output.stem + "-" + label + ".npz"),
                                **trial,
                            )
            write_csv(output, rows)
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    task = p.add_subparsers(dest="mode", required=True)
    gen = task.add_parser("generate")
    gen.add_argument("web", type=Path)
    gen.add_argument("root", type=Path)
    gen.add_argument("--threads", type=int, default=4)
    gen.add_argument("--return-state", action="store_true")
    gen.add_argument("--measure", action="store_true")
    gen.add_argument(
        "--task", choices=("none", "depth", "hips", "both"), default="none"
    )
    gen.add_argument("--inward", action="store_true")
    fit_p = task.add_parser("learn")
    for name in ("weights", "start", "output"):
        fit_p.add_argument(name, type=Path)
    fit_p.add_argument("examples", nargs="+", type=Path)
    fit_p.add_argument("--probes", nargs="+", type=Path, default=[])
    fit_p.add_argument("--device", default="cpu")
    fit_p.add_argument("--adapt-memory", action="store_true")
    fit_p.add_argument("--adapt-response", action="store_true")
    fit_p.add_argument("--hinges", action="store_true")
    fit_p.add_argument("--response-hinges", action="store_true")
    fit_p.add_argument("--seed", type=int, default=7)
    check = task.add_parser("evaluate")
    match = task.add_parser("compare")
    for name in ("weights", "web", "output"):
        match.add_argument(name, type=Path)
    match.add_argument("actors", nargs="+", type=Path)
    for name in ("weights", "web", "output"):
        check.add_argument(name, type=Path)
    for cmd in (gen, check, match):
        cmd.add_argument("--widths", nargs="+", type=int, required=cmd is not match)
        cmd.add_argument(
            "--shape",
            nargs=3,
            type=float,
            default=(1, 1, 1),
            metavar=("FEMUR", "TIBIA", "LUMBAR"),
        )
    for cmd in (check, match):
        cmd.add_argument("--held", action="store_true")
        cmd.add_argument("--seeds", nargs="+", type=int, default=[])
        cmd.add_argument("--sigma", type=float, default=0.0015)
    check.add_argument("--flat", action="store_true")
    check.add_argument("--shared-feedback", action="store_true")
    check.add_argument("--save", action="store_true")
    visit = task.add_parser("visits")
    visit.add_argument("student", type=Path)
    visit.add_argument("examples", nargs="+", type=Path)
    visit.add_argument("--threads", type=int, default=4)
    visit.add_argument("--lanes", type=int, default=64)
    visit.add_argument("--seed", type=int, default=1239)
    visit.add_argument("--inward", action="store_true")
    visit.add_argument("--low", type=float, default=0.0001)
    visit.add_argument("--high", type=float, default=0.002)
    kwargs = vars(p.parse_args())
    {
        "generate": generate,
        "learn": learn,
        "evaluate": evaluate,
        "compare": compare,
        "visits": visits,
    }[kwargs.pop("mode")](**kwargs)
