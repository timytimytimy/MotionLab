"""Paired low-rank parameter search in native MuJoCo. No tracking targets in the policy."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from kit_depth import (
    ADAPTED,
    CONTACT_DIM,
    Policy,
    embed,
    model,
    passes,
    read,
    rollout,
    score,
    sha,
)

GOAL = 180
SCALES = (0.002,) * 4 + (0.005,) * 4


def rms(x):
    return float(np.sqrt(np.mean(x * x)))


def normalize(x):
    scale = rms(x)
    if not np.isfinite(scale) or scale < 1e-12:
        raise ValueError("degenerate search basis")
    return x / scale


def scaled(d, alpha):
    return {k: alpha * v for k, v in d.items()}


def shift(p, direction, alpha):
    # Share 10% of a step with the intercept. Always retest the old task as well.
    q = p.copy()
    for k in ADAPTED:
        q[k] = p[k] + 0.1 * alpha * direction[k]
        q[k + "_slope"] = p[k + "_slope"] + 0.9 * alpha * direction[k]
    return q


def delta(policy, trace, direction):
    x = embed(trace["states"][:-1], policy.net["qin"]) - policy.net["center"]
    w = direction["weight"]
    y = np.einsum("ij,jkl,il->ik", policy.g, w, x, optimize=True)
    y += trace["obs"] @ direction["sense"].T
    return policy.f @ direction["offset"] + y @ policy.net["qout"].T


def calibrate(raw, proposed, target):
    """One scalar for both signs, using actual clipped excitation on the same states."""
    base = raw.clip(0, 1)
    a = target / rms(proposed)

    def magnitude(z):
        return np.hypot(
            rms(np.clip(raw + z, 0, 1) - base), rms(np.clip(raw - z, 0, 1) - base)
        ) / np.sqrt(2)

    for _ in range(12):
        ratio = target / magnitude(proposed * a)
        a *= ratio
        if abs(ratio - 1) < 1e-7:
            break
    if not np.isfinite(a) or abs(magnitude(proposed * a) / target - 1) > 1e-5:
        raise ValueError("unmatched perturbation")
    return a


def first(trace):
    n = int(trace["period"])
    return {
        "period": n,
        "states": trace["states"][: n + 1],
        "obs": trace["obs"][:n],
        "u": trace["u"][:n],
    }


def directions(net, trace, seed):
    """PCs of observed commands and of the closed-loop response, recomputed each round."""
    pol = Policy(net, GOAL)
    f, g, q = pol.f, pol.g, net["qout"]
    rng = np.random.default_rng(seed)
    inv = np.linalg.pinv(f)
    x = embed(trace["states"][:-1], net["qin"]) - net["center"]
    u = trace["u"]
    _, _, axes = np.linalg.svd(u - u.mean(0), full_matrices=False)
    # Time profile inferred from movement in excitation space, zero near steady rest.
    swing = normalize((u - u[-len(u) // 10 :].mean(0)) @ axes[0])
    # Left singular vectors of the phase-dependent, state-scaled feedback Jacobian.
    jac = pol.weight * x.std(0)
    gram = np.einsum("jkl,jml->km", jac, jac)
    modes = np.linalg.eigh(gram)[1][:, ::-1]
    diff = x - x[-len(x) // 10 :].mean(0)
    response = np.einsum("ij,jkl,il->ik", g, pol.weight, diff, optimize=True)
    _, _, feedback_axes = np.linalg.svd(response, full_matrices=False)
    bank = [
        axes[0],
        q @ feedback_axes[0],
        axes[1],
        q @ modes[:, 0],
        axes[0],
        q @ feedback_axes[0],
        axes[2],
        q @ modes[:, 1],
    ]
    # Regularized regression on current support observations. Never used as a
    # reference in the rollout. Small-variance channels must not dominate.
    obs = trace["obs"][:, :CONTACT_DIM]
    scale = np.maximum(obs.std(0), 0.01)
    z = (obs - obs.mean(0)) / scale
    ridge = np.linalg.solve(z.T @ z + len(z) * 0.1 * np.eye(z.shape[1]), z.T)
    for i, axis in enumerate(bank):
        mod = normalize(g[:, 1:] @ rng.normal(size=g.shape[1] - 1))
        nominal = normalize((swing * (1 + 0.2 * mod))[:, None] * axis)
        v = modes[:, i % 4]
        proj = np.einsum("k,jkl->jl", v, pol.weight)
        signal = ((g @ proj) * x).sum(1)
        beta = (ridge @ signal) / scale
        # Match the nominal excitation to A while allowing a different derivative.
        dw = v[None, :, None] * proj[:, None, :]
        ds = np.zeros_like(pol.sense)
        ds[:, :CONTACT_DIM] = v[:, None] * beta * 0.5
        sensor = obs @ beta * 0.5
        changed = (signal + sensor)[:, None] * (q @ v)
        # Limit the part that the time-only projection cannot reproduce.
        gain = min(
            0.75 / rms(changed - changed.mean(0)),
            0.045 / max(rms(changed - f @ (inv @ changed)), 1e-12),
        )
        b = {
            "weight": dw * gain,
            "sense": ds * gain,
            "offset": inv @ (nominal - changed * gain),
        }
        a = {
            "weight": np.zeros_like(dw),
            "sense": np.zeros_like(ds),
            "offset": inv @ delta(pol, trace, b),
        }
        yield {"A": a, "B": b}


def make_pairs(centers, traces, seed):
    # At round one both traces are identical. Later compare each pair on a common
    # design trace, then calibrate each arm on its own current states.
    pol = {k: Policy(p, GOAL) for k, p in centers.items()}
    raw = {k: p.batch(traces[k]) for k, p in pol.items()}
    for i, (pair, target) in enumerate(
        zip(directions(centers["B"], traces["B"], seed), SCALES, strict=True)
    ):
        stats = {}
        increments = {}
        for k, proposal in pair.items():
            d = delta(pol[k], traces[k], proposal)
            scale = calibrate(raw[k], d, target)
            pair[k] = scaled(proposal, scale)
            stats[k] = {
                sign: rms((raw[k] + s * scale * d).clip(0, 1) - raw[k].clip(0, 1))
                for sign, s in (("plus", 1), ("minus", -1))
            }
            increments[k] = delta(pol[k], traces["B"], pair[k])
        stats["projection"] = max(
            rms(
                (raw["B"] + s * increments["B"]).clip(0, 1)
                - (raw["B"] + s * increments["A"]).clip(0, 1)
            )
            / target
            for s in (1, -1)
        )
        stats["dw_norm"] = float(np.linalg.norm(pair["B"]["weight"]))
        yield i, pair, stats


def evaluate_trace(trace, goal):
    if "solver_steps" in trace or not all(np.isfinite(x).all() for x in trace.values()):
        steps = trace.get("solver_steps", len(trace.get("u", [])))
        return {
            "steps": steps,
            "category": 0,
            "rank": [0],
            "recovered": False,
            "passed": False,
        }
    m, w = trace["metrics"], trace["loads"]
    row = score(trace, goal)[0]
    returned = score(trace, 1e-6)[0]["passed"]
    events = {
        "foot": m[:, 3] >= 30,
        "drift": np.abs(m[:, :2]).max(1) >= 30,
        "unload": w[:, :, :2].min((1, 2)) <= 0,
        "other": w[:, :, 2].max(1) >= 1,
    }
    bad = np.flatnonzero(np.logical_or.reduce(list(events.values())))
    count = int(bad[0]) if bad.size else len(m)
    incident = [k for k, v in events.items() if count < len(m) and v[count]]
    peak = int(m[:, 2].argmax())
    at150 = np.flatnonzero(m[:, 2] >= 150)

    def back(i):
        if i < 5:
            return None
        return float((m[i, 0] - m[i - 5, 0]) * 20)

    if bad.size:
        rank = [1, count, -max(m[count, 3], abs(m[count, :2]).max())]
    elif not returned:
        rank = [2, -abs(row["end_mm"]), -row["return_speed_mm_s"]]
    else:
        rank = [
            3,
            -abs(row["depth_mm"] - goal),
            -abs(back(peak) or 0),
            -abs(row["end_mm"]),
            -float(np.mean(trace["u"] ** 2)),
            -rms(np.diff(trace["u"], axis=0)),
        ]
    row.update(
        steps=len(m),
        rank=rank,
        category=rank[0],
        recovered=returned,
        first_failure=incident,
        prefix=count,
        valid_mm=float(m[:count, 2].max(initial=0)),
        posterior_at150=back(at150[0]) if at150.size else None,
        posterior_bottom=back(peak),
        saturation=float(np.mean(trace["u"] >= 1)),
        load_asymmetry_N=float(np.mean(abs(w[:, :, 0] - w[:, :, 1]))),
    )
    return row


def proposal(net, trace, pairs, results):
    # Invalid pairs cannot influence a gradient. Give tied ranks equal weight.
    keys = [tuple(r["rank"]) for r in results]
    valid = [
        i for i in range(len(pairs)) if min(keys[2 * i][0], keys[2 * i + 1][0]) > 0
    ]
    pool = [keys[2 * i + j] for i in valid for j in (0, 1)]

    def midrank(key):
        return sum((v < key) + 0.5 * (v == key) for v in pool)

    weights = [
        midrank(keys[2 * i]) - midrank(keys[2 * i + 1]) if i in valid else 0
        for i in range(len(pairs))
    ]
    if not any(weights):
        return net, weights, 0.0
    d = {
        name: sum(v * pair[name] for v, pair in zip(weights, pairs, strict=True))
        for name in ADAPTED
    }
    p = Policy(net, GOAL)
    cap = max(
        [SCALES[i // 2] for i, r in enumerate(results) if r["recovered"]]
        or [min(SCALES)]
    )
    scale = calibrate(p.batch(trace), delta(p, trace, d), cap)
    return shift(net, d, scale), weights, cap


def attempt(folder, m, p, goal, name, center=None):
    start = time.monotonic()
    run = rollout(m, p, goal, 1)
    row = evaluate_trace(run, goal)
    row.update(name=name, goal=goal, time_s=time.monotonic() - start)
    if center is not None and row["category"]:
        old = Policy(center, goal).batch(run).clip(0, 1)
        row["executed_rms"] = rms(run["u"] - old)
    np.savez(folder / (name + ".npz"), **run)
    print(
        name,
        row["steps"],
        round(row.get("depth_mm", 0), 2),
        "recovered" if row["recovered"] else row.get("first_failure", "solver"),
        row.get("prefix", 0),
        flush=True,
    )
    return row, run


def accept(shallow, deep, prev):
    return (
        passes([shallow], 1, 160)
        and deep["recovered"]
        and abs(deep["depth_mm"] - GOAL) < abs(prev - GOAL)
    )


def search_round(folder, m, centers, traces, seed):
    results = {k: [] for k in centers}
    pairs = {k: [] for k in centers}
    matched = []
    for i, pair, stats in make_pairs(centers, traces, seed):
        matched.append(stats)
        for k, p in centers.items():
            pairs[k].append(pair[k])
            for sign, a in (("plus", 1), ("minus", -1)):
                name = f"{k}_{i}_{sign}"
                trial = shift(p, pair[k], a)
                info, _ = attempt(folder, m, trial, GOAL, name, p)
                info.update(target_rms=SCALES[i], calibrated_rms=stats[k][sign])
                results[k].append(info)
    record = {"seed": seed, "pairs": matched, "arms": {}}
    for k, p in centers.items():
        rows = results[k]
        best = max(range(len(rows)), key=lambda i: rows[i]["rank"])
        winner = shift(p, pairs[k][best // 2], 1 if best % 2 == 0 else -1)
        np.savez_compressed(folder / (k + "_best.npz"), **winner)
        nxt, ranks, scale = proposal(p, traces[k], pairs[k], rows)
        path = folder / (k + "_proposal.npz")
        np.savez_compressed(path, **nxt)
        nxt = read(path)
        shallow, _ = attempt(folder, m, nxt, 160, k + "_160", p)
        deep, run = attempt(folder, m, nxt, GOAL, k + "_180", p)
        before = float(traces[k]["metrics"][:, 2].max())
        ok = accept(shallow, deep, before)
        gain = deep["depth_mm"] - before if ok else 0
        signal = (
            rows[best]["recovered"] and rows[best]["depth_mm"] >= 165
        ) or gain >= 2
        if ok:
            centers[k], traces[k] = nxt, run
        np.savez_compressed(folder / (k + "_center.npz"), **centers[k])
        record["arms"][k] = {
            "candidates": rows,
            "weights": ranks,
            "cap": scale,
            "best": rows[best]["name"],
            "shallow": shallow,
            "deep": deep,
            "accepted": ok,
            "gain_mm": gain,
            "before_mm": before,
            "signal": signal,
            "steps": sum(r["steps"] for r in rows + [shallow, deep]),
        }
    return record


def test(folder, m):
    results = {}
    for k in ("A", "B"):
        policy = read(folder / (k + "_center.npz"))
        results[k] = {}
        for goal in (160, 180, 170):
            run = rollout(m, policy, goal, 3)
            np.savez(folder / f"test_{k}_{goal}.npz", **run)
            rows = score(run, goal) if "u" in run else []
            steps = len(run["u"]) if rows else run["solver_steps"]
            results[k][goal] = {
                "steps": steps,
                "passed": passes(rows, 3, goal),
                "rows": rows,
            }
    (folder / "test.json").write_text(json.dumps(results, indent=2))
    return results


def search(out, seed):
    checked = json.loads((out / "check.json").read_text())
    if not checked["passed"] or sha(out / "init.npz") != checked["init_sha"]:
        raise ValueError("require verified checkpoint")
    start = time.monotonic()
    m = model()
    centers = {k: read(out / "init.npz") for k in "AB"}
    baseline = read(out / "baseline.npz")
    traces = {
        k: first(baseline) | {"metrics": baseline["metrics"][: int(baseline["period"])]}
        for k in "AB"
    }
    total = checked["steps"]
    stale = 0
    for it in range(1, 5):
        folder = out / f"round{it}"
        folder.mkdir(exist_ok=False)
        r = search_round(folder, m, centers, traces, seed + it - 1)
        total += sum(a["steps"] for a in r["arms"].values())
        stale = (
            0
            if any(a["accepted"] and a["gain_mm"] >= 0.5 for a in r["arms"].values())
            else stale + 1
        )
        r.update(
            steps_incl_check=total,
            elapsed_search_s=time.monotonic() - start,
            stale=stale,
        )
        (folder / "results.json").write_text(json.dumps(r, indent=2))
        for k, a in r["arms"].items():
            print(
                it, k, a["best"], a["accepted"], a["gain_mm"], a["signal"], flush=True
            )
        if it == 1 and not any(a["signal"] for a in r["arms"].values()):
            print("Stop: no M1 signal", total, flush=True)
            return
        if stale >= 2:
            print("Stop updates: two rounds without material progress", flush=True)
            break
    tests = test(folder, m)
    total += sum(r["steps"] for d in tests.values() for r in d.values())
    print("Final", total, time.monotonic() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    search(args.out, args.seed)
