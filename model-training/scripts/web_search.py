"""Compare trajectory proposals in unmodified forward physics. Keep failed trials separate."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from squat_distill import setup, simulate


def proposals(seed, aux):
    if aux is None:
        center = seed
        delta = seed - seed[0]
    else:
        center = np.pad(aux, ((0, len(seed) - len(aux)), (0, 0)), mode="edge")
        delta = seed - center
    # Time-local perturbations along the inverse solution and leading synergies.
    _, _, basis = np.linalg.svd(seed - seed.mean(0), full_matrices=False)

    def command(w):
        time = np.linspace(0, 1, len(center))
        gain = np.stack([np.interp(time, np.linspace(0, 1, len(c)), c) for c in w.T], 1)
        return np.clip(center + delta * gain[:, :1] + gain[:, 1:] @ basis[:3], 0, 1)

    return command


def run(t, a):
    with np.load(a.source) as f:
        np.testing.assert_array_equal(f["names"], t.env.session.names)
        if str(f["stance"]) != t.stance or f["verified"]:
            raise ValueError("reference metadata")
        t.reset_pose = f["q0"]
        t.depth_mm = int(f["goal_mm"])
        seed, depth = f["u"], f["depth"]
    aux = None
    if a.aux:
        with np.load(a.aux) as f:
            np.testing.assert_array_equal(f["names"], t.env.session.names)
            if str(f["stance"]) != t.stance or int(f["goal_mm"]) != t.depth_mm:
                raise ValueError("wrong auxiliary task")
            if (
                str(f["reason"]) != "recovered"
                or max(f["depth"]) < t.depth_mm
                or int(f["lock"]) < 50
                or str(f["contact"]) != "mesh-normal-v2"
            ):
                raise ValueError("unverified auxiliary")
            aux = f["u"]
    a.out.mkdir(parents=True, exist_ok=False)
    command = proposals(seed, aux)
    rng = np.random.default_rng(7)
    mean = np.zeros((4, 4))
    scale = np.ones_like(mean) * 0.03
    if aux is not None:
        mean[:, 0] = a.radius
        scale *= 40 * a.radius
    best = None
    for g in range(a.rounds):
        candidates = [mean] + [rng.normal(mean, scale) for _ in range(a.population - 1)]
        scores = []
        for i, w in enumerate(candidates):
            path = a.out / f"{g}-{i}.npz"
            np.save(a.out / f"{g}-{i}-weights.npy", w)
            u = command(w)
            try:
                r = simulate(t, u, path)
            except RuntimeError as error:
                if (
                    not error.args
                    or not isinstance(error.args[0], dict)
                    or error.args[0].get("valid_transition") is not False
                ):
                    raise
                print(
                    json.dumps(
                        {
                            "round": g,
                            "index": i,
                            "reason": "invalid",
                            "detail": str(error),
                        }
                    ),
                    flush=True,
                )
                scores.append((False, -1, -np.inf))
                continue
            with np.load(path) as f:
                track = float(
                    np.mean(
                        abs(
                            np.pad(f["depth"], (0, len(depth) - r["n"]), mode="edge")
                            - depth
                        )
                    )
                )
            ok = r["reason"] == "recovered"
            key = (
                ok,
                r["lock"],
                -track - abs(r["final"]) - abs(r["peak"] - t.depth_mm),
            )
            scores.append(key)
            print(json.dumps(dict(round=g, index=i, track_mm=track, **r)), flush=True)
            if ok and (best is None or key > best[0]):
                best = key, path
        elite = np.array(
            [
                candidates[i]
                for i in sorted(
                    range(len(scores)), key=scores.__getitem__, reverse=True
                )[:2]
            ]
        )
        mean = elite.mean(0)
        scale = elite.std(0)
    if best:
        with np.load(best[1]) as f:
            result = simulate(t, f["u"], a.out / "verified.npz")
        if result["reason"] != "recovered":
            raise ValueError("replay failed")
        (a.out / "selected.txt").write_text("verified")
        print(json.dumps(dict(selected=best[1].stem, **result)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "source", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--aux", type=Path)
    parser.add_argument("--radius", type=float, default=0.001)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--population", type=int, default=3)
    args = parser.parse_args()
    if args.population < 3 or args.rounds < 1 or not 0 < args.radius <= 1:
        parser.error(
            "expected at least three candidates, one round and radius in (0,1]"
        )
    torch.set_num_threads(1)
    with np.load(args.source) as source:
        trial = setup(args.root, str(source["stance"]))
    try:
        run(trial, args)
    finally:
        trial.env.close()
