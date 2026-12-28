"""Cross-body conditional fitting on verified movements and actual physical responses.

No example, frame number, trajectory or neighbor search is used at inference.
Both updates are fitted into the existing FamilyMotor checkpoint format.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from conditioned_motor import (
    admitted,
    fit_responses,
    population_features,
    response_features,
)
from deep_feedback import simulate
from family_cohort import digest, labels, training
from family_ppo import load_starts
from family_scale import save, sha
from family_study import key, load_policy, store, subject
from student_data import require_history
from subjects import build


def interpolation_matrix(features, linear_weight):
    """Minimize a weighted parameter norm subject to nominal training constraints.

    The linear trend carries extrapolation. Penalize the nonlinear residual, with
    a separate scale chosen on entire held-out training bodies. Return a matrix
    used *only* to fit the encoder and to diagnose its sensitivity.
    """
    if features.ndim != 2 or features.shape[1] <= 4 or linear_weight <= 0:
        raise ValueError("Need a linear skip and nonlinear features")
    scale = features.new_ones(features.shape[1])
    scale[:4] = linear_weight
    scale[4:] *= (2.0 / (len(scale) - 4)) ** 0.5
    # Reserve a weak high-frequency band for nearby but distinct stances.
    # Suppress its contribution outside the demonstrated conditions.
    scale[-max(1, (len(scale) - 4) // 8) :] *= 0.05
    w = features * scale
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    if len(s) != len(w) or s[-1] < 1e-9 * s[0]:
        raise ValueError("Indistinguishable training conditions")
    return (scale[:, None] * vh.T / s) @ u.T


def body_errors(feature, linear_weight, gram, bodies):
    """Delete complete subjects. The Gram matrix describes targets, not inputs."""
    if len(feature) != len(gram) or len(bodies) != len(feature):
        raise ValueError("Incompatible training records")
    error = []
    for b in sorted(set(bodies)):
        test = torch.as_tensor([name == b for name in bodies])
        train = ~test
        pred = feature[test] @ interpolation_matrix(feature[train], linear_weight)
        diff = torch.eye(len(feature), dtype=feature.dtype)[test].clone()
        diff[:, train] = -pred
        error.append(float(((diff @ gram) * diff).sum(1).mean()))
    return float(np.mean(error))


@torch.no_grad()
def smooth_encoder(net, conditions, names, h, seed=7, width=1024):
    """Select an input feature scale using only the nominal training subjects."""
    if net.knots is None or (conditions[0].float() != net.origin.float()).any():
        raise ValueError("Expected the original hinge encoder and donor")
    x = (conditions.float().double() - net.origin) / net.units
    latent = net.encode(conditions.float().double())[:, : net.encoder.shape[1]]
    # All conditions have a shared recurrent coordinate system. Score held-out
    # offsets in observation and muscle space, not in arbitrary latent units.
    previous = torch.cat([torch.zeros_like(h[:1]), h[:-1]])
    design = torch.cat([torch.ones_like(previous[:, :1]), previous], 1)
    y = net.readout.reshape(latent.shape[1], len(design[0]), -1)
    targets = (latent @ (design @ y).flatten(1)).reshape(len(x), len(h), -1)
    gram = x.new_zeros(len(x) - 1, len(x) - 1)
    for block in targets[1:].split([net.expected.shape[1], net.nominal.shape[1]], -1):
        z = block.flatten(1)
        g = z @ z.T
        gram += g / g.diag().mean().clamp_min(1e-12)
    gen = torch.Generator().manual_seed(seed)
    W = torch.randn((4, width), generator=gen, dtype=x.dtype)
    phi = (2 * torch.pi) * torch.rand(width, generator=gen, dtype=x.dtype)
    subjects = [c.split("-", 1)[1] for c in names[1:]]

    def projection(frequency):
        p = W * frequency
        p[:, -width // 8 :] = W[:, -width // 8 :] * 6.0
        return p

    trials = []
    for frequency in (0.75, 1.5, 3.0):
        F = population_features(x[1:], projection(frequency), phi)
        for weight in (1.0, 4.0):
            score = body_errors(F, weight, gram, subjects)
            trials.append((score, frequency, weight))
    score, frequency, weight = min(trials)
    F = population_features(x[1:], projection(frequency), phi)
    mat = interpolation_matrix(F, weight)
    fit = mat @ latent[1:]
    err = float((F @ fit - latent[1:]).abs().max())
    if not err < 1e-7:
        raise ValueError("Training codes changed")
    net.knots = None
    net.projection = nn.Parameter(projection(frequency))
    net.phase = nn.Parameter(phi)
    net.encoder = nn.Parameter(fit)
    return {
        "cross_validation": trials,
        "folds": len(set(subjects)),
        "error": score,
        "frequency": frequency,
        "linear_weight": weight,
        "max_code_error": err,
    }


def response_directions(design, subjects, selected, strength=0.05):
    """Smallest update penalizing change on other training bodies.

    Suppress *all* stance-only features to preserve the old stance-specific
    response on the neutral body. There is no per-condition switch.
    """
    if not selected or len(selected) != len(set(selected)) or strength <= 0:
        raise ValueError("Invalid measured conditions")
    delta = design - subjects
    neutral = subjects.abs().amax(0) > 0
    delta[:, neutral] = 0.0
    q = delta[selected]
    keep = torch.ones(len(delta), dtype=torch.bool)
    keep[selected] = False
    z = delta[keep]
    # Woodbury form avoids a dense feature-by-feature solve.
    ridge = strength * (q.square().sum(-1).mean())
    if not ridge > 0:
        raise ValueError("No shape-dependent feedback direction")
    basis = q.T - z.T @ torch.linalg.solve(
        z @ z.T + ridge * torch.eye(len(z), dtype=z.dtype), z @ q.T
    )
    Q, _ = torch.linalg.qr(basis, mode="reduced")
    if torch.linalg.matrix_rank(q @ Q) < len(selected):
        raise ValueError("New feedback targets are not distinguishable")
    return Q, torch.linalg.inv(q @ Q)


@torch.no_grad()
def add_feedback(net, conditions, meta, h, folders, student_sha):
    from copy import deepcopy

    samples, probes, logs = {}, {}, {}
    for folder in folders:
        with (folder / "admission.json").open() as f:
            record = json.load(f)
        if not record["admitted"] or record["case"] != folder.name:
            raise ValueError("Unverified physical example")
        i = meta["conditions"].index(folder.name)
        m, x, info = subject(folder, {})
        with np.load(folder / "serial.npz", allow_pickle=False) as f:
            examples = admitted(m, dict(f), meta["goal"], meta["block"])
        if (
            not np.array_equal(examples[1][0], x)
            or info["key"] != folder.name
            or not np.allclose(examples[0], conditions[i].numpy(), rtol=0, atol=1e-8)
        ):
            raise ValueError("Changed body or reset")
        cfg = json.loads((folder / "visits/config.json").read_text())
        if cfg["student"] != student_sha or not cfg["family"] or i in probes:
            raise ValueError("Branch source mismatch")
        logs[folder.name] = {
            k: cfg[k]
            for k in ("seed", "active", "invalid", "remote", "restored", "steps")
        }
        probes[i] = folder / "interior"
        samples[i] = examples
    ref = deepcopy(net)
    ordered = [samples.get(i) for i in range(len(conditions))]
    cost = fit_responses(
        ref,
        h,
        torch.linalg.pinv(h, rtol=1e-10),
        conditions,
        ordered,
        probes,
        meta,
        adapt_response=True,
    )
    x = (conditions - net.origin) / net.units
    baseline = x.clone()
    baseline[:, 1:] = 0.0
    values = response_features(x, net.feedback_knots)
    std = response_features(baseline, net.feedback_knots)
    ids = list(probes)
    Q, inverse = response_directions(values, std, ids)

    def weights(n):
        r = n.response_context.shape[1]
        return (values[ids] @ n.response_context) @ n.response_map.view(r, -1)

    target = weights(ref)
    diff = target - weights(net)
    net.response_context = nn.Parameter(torch.cat([net.response_context, Q], 1))
    new = (inverse @ diff).view(-1, net.response_map.shape[1])
    net.response_map = nn.Parameter(torch.cat([net.response_map, new], 0))
    error = float((weights(net) - target).abs().max())
    if not error < 1e-6 or (std @ Q).abs().max() > 1e-8:
        raise ValueError("Feedback projection did not preserve the measured targets")
    return {"sources": logs, "steps": cost, "max_code_error": error}


@torch.no_grad()
def fit(student, web, cache, output, folders, smooth, feedback, seed=7):
    """All arms start with the same physically admitted demonstrations."""
    torch.set_num_threads(1)
    start = time.perf_counter()
    net, meta = load_policy(student)
    require_history(meta)
    if meta.get("cohort") != digest() or meta.get("rl_conditions"):
        raise ValueError("Expected an unmodified supervised student")
    if output.exists():
        raise FileExistsError(output)
    net.eval().requires_grad_(False)
    names = meta["conditions"]
    subset = training(names, 512)
    wanted = set(names)
    data = {}
    memory = []
    for s, widths in subset:
        selected = [w for w in widths if key(w, s) in wanted]
        if not selected:
            continue
        m = build(s)
        x, c = load_starts(m, web, selected, s, "cpu", torch.float64, cache)
        for k, xx, cc in zip(labels([(s, selected)]), x, c, strict=True):
            data[k] = cc
            if k != names[0]:
                continue
            tape = simulate(
                m, xx.numpy(), net.controller(cc), meta["block"], meta["period"]
            )
            _, states, _ = admitted(m, tape, meta["goal"], meta["block"])
            code = net.encode(cc)
            last = None
            for state in torch.from_numpy(states):
                _, last = net(state, code, last)
                memory.append(last)
    if set(data) != wanted or not memory:
        raise ValueError("Missing training resets")
    conditions = torch.stack([data[k] for k in names])
    h = torch.stack(memory).double()
    inputs = sha(student)
    probes = {}
    for folder in folders:
        for kind in ("interior", "visits"):
            info = json.loads((folder / kind / "config.json").read_text())
            probes[folder.name + "-" + kind] = info["steps"]
    config = {
        "inputs": inputs,
        "conditions": names,
        "cohort": digest(),
        "smooth": smooth,
        "feedback": feedback,
        "seed": seed,
        "common_probe_steps": probes,
        "branch_budget": sum(probes.values()),
        "donor_steps": meta["period"],
    }
    output.mkdir(parents=True)
    store(output / "config.json", config)
    net.double()
    metrics = {}
    if smooth:
        metrics["fit"] = smooth_encoder(net, conditions, names, h, seed)
    if feedback:
        metrics["feedback"] = add_feedback(net, conditions, meta, h, folders, inputs)
    with (output / "curve.jsonl").open("x") as f:
        print(json.dumps(metrics, allow_nan=False), file=f)
    record = dict(**meta, state=net.float().state_dict(), transfer=config)
    save(record, output / "policy.pt")
    summary = dict(
        **metrics, policy=sha(output / "policy.pt"), wall_s=time.perf_counter() - start
    )
    store(output / "summary.json", summary)
    print(output, summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("student", type=Path)
    p.add_argument("web", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--cache", type=Path, default=Path("reset"))
    p.add_argument("--smooth", action="store_true")
    p.add_argument("--feedback", action="store_true")
    p.add_argument("--seed", type=int, default=7)
    fit(**vars(p.parse_args()))
