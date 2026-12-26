"""Evaluate the recorded, pre-PPO search result on the original and deeper task."""

import argparse
import json
from pathlib import Path

import numpy as np
from dip_policy import Dip, initial


def recorded_theta(records, *, index=None):
    # Repeat the seed-7 draws using archived rankings; no new scoring or learning.
    rng = np.random.default_rng(7)
    mean = np.array([0.34, 0.0, 0.0, 0.0])
    sd = np.array([0.06, 0.085, 0.04, 0.03])
    candidates = []
    if len(records) != 12:
        raise ValueError("expected two complete batches")
    for end in (6, 12):
        candidates.extend(mean + rng.normal(size=(6, 4)) * sd)
        valid = [i for i, r in enumerate(records[:end]) if r["score"] is not None]
        elite = sorted(valid, key=lambda i: records[i]["score"])[-3:]
        if len(elite) < 2:
            raise ValueError("scores")
        params = np.array([candidates[i] for i in elite])
        mean = params.mean(0)
        sd = np.sqrt(0.5 * sd**2 + 0.5 * params.var(0))
    if records[elite[-1]]["reason"] != "recovered":
        raise ValueError("archive")
    return params[-1] if index is None else candidates[index]


def reconstruct(archive, prior):
    matrix = initial(recorded_theta(archive["search"]), prior)
    batch = np.repeat(matrix[None], 6, axis=0)
    batch[:, 2:] += np.random.default_rng(9).normal(size=(6, 2, 1)) * 0.025
    before = archive["ppo"]["selected"]["before"]
    picks = [
        i
        for i, row in enumerate(archive["cross"])
        if set(row) == {"0.25", "0.5"}
        and all(v["reason"] == "recovered" and v["valid"] for v in row.values())
        and row["0.5"]["peak_mm"] == before["peak_mm"]
    ]
    if len(picks) != 1 or len(archive["cross"]) != 6:
        raise ValueError("archived selection")
    return batch[picks[0]].astype(np.float32)


def run(folder, ms, trained=None):
    archive = json.loads(
        (Path(__file__).resolve().parents[1] / "handbook/dip-policy.json").read_text()
    )
    if trained is None:
        prior = folder / "data"
        prefix = "warm"
    else:
        from stable_baselines3 import PPO

        model = PPO.load(trained / "policy", device="cpu")
        with np.load(trained / "decoder.npz") as z:
            prior = dict(z)
        prefix = "policy"
    for task in ("dip", "shallow"):
        e = Dip(prior, ms, task=task)
        try:
            obs, _ = e.reset(seed=7)
            if task == "dip":
                prior = e.prior
                if trained is None:
                    matrix = reconstruct(archive, prior)
            states = [e.raw]
            requests = []
            rows = []
            for _ in range(e.body.horizon):
                a = (
                    matrix @ obs[:2]
                    if trained is None
                    else model.predict(obs, deterministic=True)[0]
                )
                obs, _, end, cut, r = e.step(a)
                requests.append(a)
                states.append(e.raw)
                if r["valid_transition"]:
                    rows.append(
                        [
                            e.body.elapsed * 10,
                            e.drop * 1000,
                            e.dx * 1000,
                            np.degrees(r["knee"]),
                            r["support_N"],
                            r["slip_m"] * 1000,
                            r["momentum_error_Ns"],
                            int(r["bottom"]),
                            e.body.lock,
                        ]
                    )
                if end or cut:
                    break
            peak = max((x[1] for x in rows), default=None)
            key = f"{prefix}-{task}-{ms}"
            result = {
                "task": task,
                "ms": ms,
                "source": prefix,
                "goal_mm": e.body.goal * 1000,
                "valid": len(rows),
                "stop_ms": e.body.session.clock.steps * ms,
                "reason": r["reason"],
                "success": r["success"],
                "lock": e.body.lock,
                "peak_drop_mm": peak,
                "peak_side_J": e.body.surface.peak,
            }
            if task == "dip":
                if prefix == "warm":
                    ref = (
                        archive["ppo"]["selected"]["before"]
                        if ms == 0.5
                        else next(
                            z["0.25"]
                            for z in archive["cross"]
                            if z.get("0.5", {}).get("peak_mm")
                            == archive["ppo"]["selected"]["before"]["peak_mm"]
                        )
                    )
                    if (
                        peak is None
                        or abs(peak - ref["peak_mm"]) > 1e-3
                        or len(rows) != ref["steps"]
                        or not r["success"]
                    ):
                        raise ValueError(("baseline mismatch", result))
                donor = np.array(states)
            else:
                first = next(i + 1 for i, x in enumerate(donor[1:]) if x[-4])
                if trained is None:
                    np.testing.assert_array_equal(
                        donor[: first + 1, :-5], np.array(states[: first + 1])[:, :-5]
                    )
                result["baseline_bottom_ms"] = first * 10
            print(key, result, flush=True)
            result.update(
                columns=[
                    "ms",
                    "drop_mm",
                    "dx_mm",
                    "knee_deg",
                    "support_N",
                    "slip_mm",
                    "err_z_Ns",
                    "bottom",
                    "lock",
                ],
                trace=np.round(rows, 9).tolist(),
            )
            (folder / (key + ".json")).write_text(
                json.dumps(result, allow_nan=False) + "\n"
            )
            np.savez_compressed(folder / (key + ".npz"), obs=states, actions=requests)
            if task == "dip" and not r["success"]:
                raise ValueError("policy baseline failed")
        finally:
            e.close()


def audit(folder):
    """Recover the last accepted ankle state and changes of high-level request."""
    env = Dip(folder / "data")
    out = {}
    try:
        env.reset(seed=7)
        m = env.body.m
        ankles = [m.joint("ankle_angle_" + s) for s in "rl"]
        pos = [j.qposadr[0] for j in ankles]
        vel = [m.nq + j.dofadr[0] for j in ankles]
        for p in sorted(folder.glob("*.npz")):
            if not p.stem.startswith(
                (
                    "warm-",
                    "policy-",
                    "markers-intent-",
                    "shallow-intent-",
                    "cycle-markers-",
                    "brake-markers-",
                )
            ):
                continue
            d = json.loads(p.with_suffix(".json").read_text())
            n = d["valid"]
            with np.load(p) as z:
                x = z["obs"][n].astype(float)
                row = {
                    "last_ms": n * 10,
                    "angle_deg": np.degrees(x[pos]).tolist(),
                    "speed_deg_s": np.degrees(x[vel]).tolist(),
                    "upper_deg": np.degrees([j.range[1] for j in ankles]).tolist(),
                }
                if "actions" in z:
                    row["request_changes_ms"] = (
                        10
                        * (
                            1
                            + np.flatnonzero(
                                np.any(np.diff(z["actions"], axis=0) != 0, axis=1)
                            )
                        )
                    ).tolist()
                out[p.stem] = row
    finally:
        env.close()
    (folder / "ankle.json").write_text(json.dumps(out, allow_nan=False) + "\n")
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--ms", type=float, default=0.5, choices=[0.5, 0.25])
    p.add_argument("--audit", action="store_true")
    p.add_argument("--trained", type=Path)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=True, parents=True)
    if a.audit:
        audit(a.folder)
    else:
        run(a.folder, a.ms, a.trained)
