"""Collect student states, search local excitation sequences and independently replay."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from lifters_direct import Direct
from lifters_env import Worlds
from squat_bank import configure
from web_ppo import fingerprint, load, model_id, setup

DIRECTIONS = {"front": (1, 0), "back": (-1, 0), "left": (0, 1), "right": (0, -1)}
FIELDS = ("prev", "bottom", "lock", "count", "done")


def snapshot(w):
    return [
        x.clone()
        for x in [
            *(getattr(w, k) for k in FIELDS),
            *(getattr(w.b, k) for k in w.b.state),
        ]
    ]


def restore(w, s):
    # Only branch at a real simulator state, including fiber and contact history.
    for k, x in zip(FIELDS, s[: len(FIELDS)], strict=True):
        setattr(w, k, x.clone())
    for k, x in zip(w.b.state, s[len(FIELDS) :], strict=True):
        getattr(w.b, k).copy_(x)


def student_branch(w, net, remaining, callback=None):
    rows = []
    for _ in range(remaining):
        cmd = net(w.observe())[0].mean
        rows.append(w.step(cmd)[0])
        if callback:
            callback(rows[-1])
        if w.done.item():
            break
    z = torch.stack(rows)
    status = (
        "invalid"
        if not z[:, 9].all()
        else "fall"
        if z[-1, 7]
        else "success"
        if z[-1, 8]
        else "timeout"
    )
    return status, z


def trial(w, u, callback=None):
    obs = []
    stats = []
    for act in u:
        obs.append(w.observe()[0])
        m = w.step(act[None])[0]
        stats.append(m)
        if callback:
            callback(m)
        if w.done.item():
            break
    m = torch.stack(stats)
    good = bool(m[:, 9].all() and m[-1, 8] and m[-1, 5] >= 50)
    # Cost is for ranking proposals only. Acceptance still uses the env gates.
    cost = float(
        m[:, 1].abs().mean()
        + 0.001 * m[:, 0].abs().mean()
        + 0.01 * m[:, 6].max()
        + m[:, 4].mean()
    )
    score = (
        int(good),
        int(m[:, 9].all()),
        float(m[:, 5].max()),
        -cost if np.isfinite(cost) else -1e9,
    )
    return score, torch.stack(obs), m


def local_shooting(w, seed, reference, activation):
    """Fit a short excitation correction by finite-difference shooting.
    Reference positions enter the offline loss only. No pose is imposed.
    """
    state = snapshot(w)
    horizon = min(8, len(reference) - 1, len(seed))
    if horizon < 2:
        raise ValueError("short branch")
    # Use the actual recruited channels that depart from the parent as
    # one search direction. Both sign and magnitude are chosen by rollouts.
    delta = activation[0] - w.b.act[0]
    spread = delta.norm()
    if not torch.isfinite(spread) or spread < 1e-10:
        raise ValueError("no recruitment offset")
    direction = torch.zeros_like(seed)
    direction[:horizon] = (
        delta * torch.linspace(1, 0, horizon, dtype=seed.dtype)[:, None]
    )

    def probe(gain):
        restore(w, state)
        u = (seed + gain * direction).clamp(0, 1)
        residual = []
        for i in range(horizon):
            m = w.step(u[i : i + 1])[0]
            if not m[9] or m[7] or w.done.item():
                return None
            residual.extend(
                [w.b.q[0] - reference[i + 1], w.b.act[0] - activation[i + 1]]
            )
        return torch.cat(residual)

    start = probe(0.0)
    if start is None:
        restore(w, state)
        return None
    gain = 0.0
    for _ in range(2):
        test = probe(gain + 0.25)
        if test is None:
            break
        j = (test - start) / 0.25
        proposal = (
            (gain - (start @ j) / j.square().sum().clamp_min(1e-15)).clamp(-4, 4).item()
        )
        candidate = probe(proposal)
        if candidate is None or candidate.norm() >= start.norm():
            break
        gain = proposal
        start = candidate
    restore(w, state)
    print("shooting gain", gain, flush=True)
    if not gain:
        return None
    return (seed + gain * direction).clamp(0, 1)


def search(w, seed, gen, pop, rounds):
    state = snapshot(w)
    anchor = trial(w, seed)[0]
    basis = torch.linalg.svd(seed - seed.mean(0), full_matrices=False).Vh[:4]
    mu = seed.new_zeros((3, len(basis)))
    sigma = torch.full_like(mu, 0.002)
    best = None
    for i in range(rounds):
        elite = []
        for _ in range(pop):
            coeff = mu + sigma * torch.randn(mu.shape, generator=gen, dtype=mu.dtype)
            knots = torch.nn.functional.interpolate(
                coeff.T[None], size=len(seed), mode="linear", align_corners=True
            )[0].T
            u = (seed + knots @ basis).clamp(0, 1)
            restore(w, state)
            score, x, m = trial(w, u)
            elite.append((score, coeff))
            if score[0] and score > anchor and (best is None or score > best[0]):
                best = score, x, m, u[: len(x)]
        winners = torch.stack(
            [
                z
                for _, z in sorted(elite, key=lambda pair: pair[0], reverse=True)[
                    : max(1, (pop + 1) // 2)
                ]
            ]
        )
        mu = winners.mean(0)
        sigma = (
            winners.std(0, unbiased=False).clamp_min(1e-5)
            if len(winners) > 1
            else sigma * 0.5
        )
        print(
            "round", i, "parent", anchor, "best", max(k for k, _ in elite), flush=True
        )
    return anchor, best


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    ck = load(a.source)
    if not a.repair:
        net = Direct(ck["state"], 0.001)
        saved = torch.load(a.student, map_location="cpu", weights_only=True)
        if (
            saved["source"] != fingerprint(a.source)
            or saved["knee_model"] != model_id()
            or saved["kind"] != "direct"
        ):
            raise ValueError("student lineage")
        net.load_state_dict(saved["policy"])
    with np.load(a.parent) as demo:
        if str(demo["knee_model"]) != model_id():
            raise ValueError("physics mismatch")
        if a.repair:
            if str(demo["reason"]) != "timeout" or a.event or not a.expert:
                raise ValueError(
                    "repair requires a timed out plan, expert prefix and no pulse"
                )
        elif (
            not a.event
            or str(demo["reason"]) != "recovered"
            or demo["lock"] < 50
            or demo["contact"] != "mesh-normal-v2"
        ):
            raise ValueError("unverified parent")
        np.testing.assert_array_equal(ck["names"], demo["names"])
        if a.shoot:
            reference = torch.tensor(demo["qpos"], dtype=torch.double)
            activation = torch.tensor(demo["act"], dtype=torch.double)
        goal = int(demo["goal_mm"])
        stance = str(demo["stance"])
        u = torch.tensor(demo["u"], dtype=torch.double)
    from lifters_corpus import TRAIN

    if stance not in TRAIN:
        raise ValueError("held-out parent")
    t = setup(goal, stance)
    try:
        e = t.env
        e.reset(seed=7)
        configure(e)
        np.testing.assert_array_equal(ck["names"], e.session.names)
        w = Worlds(t, goal, 1, "cpu", a.geometry)
    finally:
        e.close()
    gen = torch.Generator().manual_seed(a.seed)
    a.out.mkdir(exist_ok=False, parents=True)
    start = a.start
    stop = start + (0 if a.repair else a.duration)
    if not (
        0 <= start <= stop < len(u) <= 300
        and a.duration > 0
        and a.population >= 2
        and a.rounds >= 1
    ):
        raise ValueError("invalid recovery window")
    prefix = []
    poses = []
    activations = []
    depth = []

    def capture():
        poses.append(w.b.q[0].clone())
        activations.append(w.b.act[0].clone())

    def save_run(name, reason):
        np.savez_compressed(
            a.out / name,
            qpos=torch.stack(poses).numpy(),
            act=torch.stack(activations).numpy(),
            depth=np.array(depth),
            names=ck["names"],
            reason=reason,
            knee_model=model_id(),
        )

    capture()

    def advance(k, cmd):
        w.b.push.zero_()
        if start <= k < stop and a.event in DIRECTIONS:
            w.b.push[0] = w.b.put(DIRECTIONS[a.event]) * a.force
        metric = w.step(cmd[None])[0]
        capture()
        depth.append(float(metric[0]))
        if w.done.item():
            raise ValueError("failed before recovery")

    if a.event in DIRECTIONS and not (np.isfinite(a.force) and a.force > 0):
        raise ValueError("invalid pulse")
    for k in range(stop):
        cmd = net(w.observe())[0].mean[0].clamp(0, 1) if not a.expert else u[k]
        if k >= start and a.event == "asymmetry":
            right = torch.tensor([str(n).endswith("_r") for n in ck["names"]])
            if not right.any():
                raise ValueError("no right channels")
            cmd = cmd.clone()
            cmd[right] *= 0.95
        if k >= start and a.event in ("early", "late"):
            j = k + (2 if a.event == "early" else -2)
            if not 0 <= j < len(u):
                raise ValueError("excitation phase outside demonstration")
            cmd = u[j]
        prefix.append(cmd)
        advance(k, cmd)
    w.b.push.zero_()
    print("branch", stop, "lock", w.lock.item(), flush=True)
    if not a.repair:
        state = snapshot(w)
        baseline, student_metrics = student_branch(
            w, net, 300 - stop, lambda m: (capture(), depth.append(float(m[0])))
        )
        save_run("student.npz", "recovered" if baseline == "success" else baseline)
        restore(w, state)
        print(
            "student", baseline, "lock", float(student_metrics[:, 5].max()), flush=True
        )
        (a.out / "baseline.json").write_text(
            json.dumps(
                {
                    "outcome": baseline,
                    "steps": len(student_metrics),
                    "event": a.event,
                    "stop": stop,
                }
            )
        )
        if baseline not in ("fall", "timeout"):
            return
    seed = u[stop:]
    if not a.repair:
        seed = torch.cat([seed, seed[-1:].expand(300 - len(u), -1)])
    if a.shoot:
        if a.repair:
            raise ValueError("shooting requires a successful parent")
        candidate = local_shooting(w, seed, reference[stop:], activation[stop:])
        if candidate is None:
            return
        best = None
        anchor = trial(w, seed)[0]
        restore(w, state)
        score, x, m = trial(w, candidate)
        print("anchor", anchor, "candidate", score, flush=True)
        if score[0] and score > anchor:
            best = score, x, m, candidate[: len(x)]
    else:
        anchor, best = search(w, seed, gen, a.population, a.rounds)
    if not best:
        print("no verified improvement", flush=True)
        return
    score, x, m, commands = best
    # Independent reset and replay of the actual student actions and pulse.
    w.reset()
    poses.clear()
    activations.clear()
    depth.clear()
    capture()
    for k, cmd in enumerate(prefix):
        advance(k, cmd)
    w.b.push.zero_()
    confirm, y, report = trial(
        w, commands, callback=lambda m: (capture(), depth.append(float(m[0])))
    )
    if not confirm[0]:
        raise ValueError("replay failed")
    torch.testing.assert_close(y, x, rtol=0, atol=1e-9)
    torch.testing.assert_close(m, report, rtol=0, atol=1e-9)
    if a.repair:
        # CEM proposals must pass both the batched model and independent native replay.
        from squat_distill import simulate
        from web_learn import train

        native = setup(goal, stance)
        candidate = a.out / "proposal.npz"
        try:
            result = simulate(
                native, torch.cat([u[:stop], commands]).numpy(), candidate
            )
        finally:
            native.env.close()
        if result["reason"] == "recovered" and result["lock"] >= 50:
            train(candidate, a.out / "bc", verify_only=True)
        return
    save_run("recovered.npz", "recovered")
    record = {
        "method": "shooting" if a.shoot else "cem",
        "rounds": a.rounds if not a.shoot else 0,
        "population": a.population,
        "baseline": baseline,
        "parent": fingerprint(a.parent),
        "student": fingerprint(a.student),
        "event": a.event,
        "stance": stance,
        "goal": goal,
        "start": start,
        "stop": stop,
        "force_N": a.force if a.event in DIRECTIONS else 0.0,
        "anchor": anchor,
        "score": score,
        "seed": a.seed,
        "source": "expert" if a.expert else "student",
    }
    np.savez_compressed(
        a.out / "verified.npz",
        x=y.numpy(),
        u=commands.numpy(),
        prefix=torch.stack(prefix).numpy(),
        metrics=report.numpy(),
        student_metrics=student_metrics.numpy(),
        metadata=json.dumps(record),
        names=ck["names"],
        knee_model=model_id(),
    )
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "student", "parent", "geometry", "out"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--event", choices=[*DIRECTIONS, "early", "late", "asymmetry"])
    cli.add_argument("--shoot", action="store_true")
    cli.add_argument("--repair", action="store_true")
    cli.add_argument("--expert", action="store_true")
    cli.add_argument("--force", type=float, default=3.0)
    cli.add_argument("--start", type=int, default=201)
    cli.add_argument("--duration", type=int, default=5)
    cli.add_argument("--seed", type=int, default=27)
    cli.add_argument("--population", type=int, default=3)
    cli.add_argument("--rounds", type=int, default=2)
    run(cli.parse_args())
