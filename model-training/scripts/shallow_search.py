"""Search muscle policies for the existing 120 mm goal. No online reference trajectory."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from dip_policy import Dip, episode, write


def expand(source):
    """Change basis without changing the policy's pre-allocation muscle request."""
    with np.load(source / "decoder.npz") as z:
        prior = dict(z)
    actor = np.load(source / "actor.npy")
    e = Dip(prior, task="shallow", horizon=200)
    try:
        e.reset(seed=7)
        b = e.body
        names = b.session.cache["reset"][1].names
        idx = np.array(
            [
                [names.index(axis + "_" + side) for side in "rl"]
                for axis in ("hip_flexion", "knee_angle", "ankle_angle")
            ]
        )
        basis = np.zeros((8, len(names)))
        for j, pair in enumerate(idx):
            basis[j, pair] = 1
        # A static direction at reset. No distance tracking, externally applied
        # shoulder force, runtime repulsion, or reference-angle controller.
        surf = b.surface
        surf.gap(b.fk.qpos)
        surf.add(b.m, b.fk)
        gradient = surf.J[:, e.h.speed].sum(0) * e.h.span
        basis[3] = gradient / np.max(abs(gradient))
        for k, axis in enumerate(
            ("flex_extension", "T12_L1_FE", "shoulder_elv", "elbow_flex"), start=4
        ):
            for suffix in ("",) if k < 6 else ("_r", "_l"):
                basis[k, names.index(axis + suffix)] = 1.0
        legs = prior["basis"][:, idx[:, 0]].T @ actor[:2]
        extended = np.vstack([legs, np.zeros((5, 2)), actor[-2:]])
        np.testing.assert_allclose(
            extended[:-2].T @ basis, actor[:2].T @ prior["basis"], atol=1e-12
        )
        return dict(prior, basis=basis, task="shallow", horizon=200), extended
    finally:
        e.close()


def proposals(samples):
    """Fit a short-horizon response model to propose constant policy weights."""
    x = np.array([r["matrix"] for r in samples])[:, :3, 0]
    # Only use the common 390 ms probe, never a rejected transition.
    y = np.array([r["probe"][:6] for r in samples])
    if not np.isfinite(y).all() or y.shape != (len(x), 6):
        raise ValueError("incomplete probes")
    model = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0]
    rng = np.random.default_rng(92)
    x = rng.uniform([0.165, 0.335, 0.27], [0.245, 0.42, 0.405], (50000, 3))
    y = np.c_[x, np.ones(len(x))] @ model
    for i, (dx, v, z) in enumerate(
        [(-33, -10, 88), (-31, 5, 85), (-30, 10, 95), (-30, 0, 90)]
    ):
        penalty = (
            ((y[:, 0] - z) / 5) ** 2
            + ((y[:, 1] - dx) / 5) ** 2
            + ((y[:, 2] - v) / 30) ** 2
            + (np.maximum(0, y[:, 4] - 27)) ** 2
            + (np.maximum(0, 1.4 - y[:, 5]) / 0.2) ** 2
        )
        if i == 3:
            penalty += ((y[:, 3] - 31) / 3) ** 2
        yield x[penalty.argmin()]


def measure(args):
    prior, w, path, ms = args
    e = Dip(prior, ms)
    b = e.body
    probe = None

    def predict(o):
        nonlocal probe
        if b.elapsed == 39:
            hip, ankle = [
                np.degrees(b.fk.joint(k + "_r").qpos[0])
                for k in ("hip_flexion", "ankle_angle")
            ]
            probe = [
                round(e.drop * 1000, 1),
                round(e.dx * 1000, 1),
                round(b.vcom[0] * 1000),
                round(hip, 2),
                round(ankle, 2),
                round(b.session.clock.gaps[1], 3),
                round(np.degrees(b.fk.joint("flex_extension").qpos[0]), 2),
            ]
        return w @ o[: w.shape[1]]

    try:
        try:
            row = episode(e, predict, path.with_suffix(".npz"))
        except ValueError as ex:
            if str(ex) not in (
                "invalid predicted shoulder gap",
                "contact geometry did not converge",
            ) and "iteration is not making good progress" not in str(ex):
                raise
            row = {
                "valid": False,
                "success": False,
                "reason": str(ex)[:50],
                "completed_windows": b.elapsed,
                "bottom": b.bottom,
            }
        result = dict(
            row,
            matrix=w.tolist(),
            probe=probe,
            geometry_retries=b.session.live.knee.geometry_retries,
            peak_side_J=float(b.surface.peak),
        )
        write(path.with_suffix(".json"), result)
        return result
    finally:
        e.close()


def dynamic(actor):
    # Columns are phase indicators, depth, vertical velocity, offset and horizontal velocity.
    rng = np.random.default_rng(128)
    for _ in range(10):
        w = np.zeros((len(actor), 6))
        w[:, :2] = actor
        w[:3, [2, 3, 5]] = rng.normal(size=(3, 3)) * [
            [0.065, 0.18, 0.2],
            [0.07, 0.17, 0.2],
            [0.052, 0.13, 0.21],
        ]
        yield w


def coupled(samples, template):
    # Fit the same short probe including the two independent trunk axes.
    x = np.array([np.asarray(r["matrix"])[[0, 1, 2, 4, 5], 0] for r in samples])
    y = np.array([r["probe"] for r in samples])[:, [0, 1, 2, 4, 6, 5]]
    model = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0]
    rng = np.random.default_rng(19)
    x = rng.uniform(
        [0.18, 0.35, 0.28, 0.08, 0.05], [0.31, 0.45, 0.41, 0.36, 0.46], (180000, 5)
    )
    y = np.c_[x, np.ones(len(x))] @ model
    seen = set()
    for dx, v, z, u in [
        (-33, -5, 88, 0),
        (-32, 0, 95, 0.4),
        (-30, 10, 89, 0.5),
        (-30, 15, 93, 1.0),
        (-35, -25, 89, 0.3),
        (-32, -5, 95, 0.6),
    ]:
        penalty = (
            ((y[:, 0] - z) / 5) ** 2
            + ((y[:, 1] - dx) / 4) ** 2
            + ((y[:, 2] - v) / 20) ** 2
            + ((y[:, 3] - 26.6) / 0.8) ** 2
            + ((y[:, 4] - u) / 0.4) ** 2
            + (np.maximum(0, 1.7 - y[:, 5]) / 0.2) ** 2
        )
        j = penalty.argmin()
        if j not in seen:
            seen.add(j)
            w = template.copy()
            w[[0, 1, 2, 4, 5], 0] = x[j]
            yield w


def search(source, out, workers, compare):
    prior, actor = expand(source)
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "decoder.npz", **prior)
    np.save(out / "start.npy", actor)
    with ProcessPoolExecutor(workers) as pool:

        def batch(prefix, items):
            jobs = [(prior, w, out / f"{prefix}{i}", 0.5) for i, w in enumerate(items)]
            return list(pool.map(measure, jobs))

        def weights(x):
            w = actor.copy()
            w[: len(x), 0] = x
            return w

        # Experimental design in weight space, never commands indexed by time.
        design = [
            [0.16, 0.32, 0.30],
            [0.225, 0.32, 0.28],
            [0.18, 0.39, 0.31],
            [0.24, 0.38, 0.35],
            [0.25, 0.45, 0.32],
            [0.3, 0.42, 0.33],
        ]
        samples = batch("exp", map(weights, design))
        fit = batch("fit", map(weights, proposals(samples)))
        best = min(range(len(fit)), key=lambda i: abs(fit[i]["probe"][2]))
        w = np.array(fit[best]["matrix"])
        rows = samples + fit + batch("latent", dynamic(w))
        if compare:
            for name, indices in [("cap", [3]), ("full", [4, 5, 6, 7])]:
                choices = []
                for k in indices:
                    for value in (
                        [0.025, 0.06, 0.12, 0.19]
                        if k == 3
                        else np.array([-1, 1]) * [0.25, 0.25, 0.10, 0.12][k - 4]
                    ):
                        trial = w.copy()
                        trial[k, 0] = value
                        choices.append(trial)
                result = batch(name, choices)
                rows.extend(result)
                if name == "full":
                    rows.extend(batch("act", coupled(samples + fit + result[:4], w)))
            rng = np.random.default_rng(20)
            choices = []
            for _ in range(8):
                trial = w.copy()
                trial[-2:] += rng.normal(size=(2, 1)) * np.array([[0.055], [0.065]])
                trial[:3, 0] *= trial[-2, 0] / w[-2, 0]
                choices.append(trial)
            rows.extend(batch("pop", choices))
    admit(rows, prior, out)


def bridge(source, out, workers):
    """Separate midpoint trial. Never count it as recovery at 120 mm."""
    with np.load(source / "decoder.npz") as z:
        prior = dict(z, task="bridge")
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "decoder.npz", **prior)
    initial = np.load(source / "start.npy")
    jobs = []
    for i in range(4):
        w = np.array(json.loads((source / f"fit{i}.json").read_text())["matrix"])
        for j, amount in enumerate([0.55, 1.0]):
            jobs.append(
                (prior, initial + (w - initial) * amount, out / f"middle{i}{j}", 0.5)
            )
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(measure, jobs))
    admit(rows, prior, out)


def admit(rows, prior, out):
    # A valid descent or a fall is insufficient for a PPO warm start.
    passed = [r for r in rows if r["valid"] and r["success"]]
    for index, row in enumerate(sorted(passed, key=lambda r: -r["return_new"])):
        matrix = np.asarray(row["matrix"])
        check = measure((prior, matrix, out / f"fine{index}", 0.25))
        if check["success"]:
            np.save(out / "actor.npy", matrix)
            return
    print("No dual-step recovery. No shallow PPO checkpoint created.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="include frozen upper-body and feedback comparisons",
    )
    parser.add_argument(
        "--bridge",
        action="store_true",
        help="run a separate 80 mm trial from a shallow search directory",
    )
    args = parser.parse_args()
    if args.bridge:
        bridge(args.source, args.output, args.workers)
    else:
        search(args.source, args.output, args.workers, args.compare)
