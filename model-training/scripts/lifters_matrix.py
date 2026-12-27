"""Deterministic held-out closed loop. No demonstration lookup or phase input."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from high_knee import HIP_SPACING
from lifters_direct import Direct
from lifters_env import Worlds
from squat_bank import configure
from web_ppo import fingerprint, load, model_id, setup

# Test combinations never used to fit or choose the students.
CASES = {
    "seen": ("520-30", 100, 0),
    "narrow": ("280-30", 100, 0),
    "toe": ("400-15", 100, 0),
    "hips": ("520-30", 105, 0),
    "push": ("520-30", 100, -5),
}


def summary(m, goal, force):
    valid = m[:, 9].astype(bool)
    n = int(np.cumprod(valid).sum())
    z = m[:n]
    reps = int(z[:, 8].sum())
    peak = int(np.argmax(z[:, 0])) if n else None
    reason = (
        "invalid"
        if n < len(m)
        else "fall"
        if z[-1, 7]
        else "recovered"
        if reps >= 2
        else "timeout"
    )
    return {
        "reason": reason,
        "valid": n,
        "peak": float(z[peak, 0]) if n else None,
        "min_gap": float(z[:, 3].min()) if n else None,
        "brake": bool(
            n and z[peak, 0] >= goal and z[peak, 2] and (z[peak + 1 :, 1] > 0.05).any()
        ),
        "lock": int(z[:, 5].max()) if n else 0,
        "reps": reps,
        "pulse_steps": max(0, min(n - 150, 5)) if force else 0,
        "recovered": bool(force and n >= 155 and z[155:, 8].any()),
    }


@torch.no_grad()
def evaluate(w, p, path, force):
    w.reset()
    b = w.b
    q = [b.q[0].clone()]
    act = [b.act[0].clone()]
    stats = []
    start = time.monotonic()
    for i in range(600):
        b.push.zero_()
        if force and 150 <= i < 155:
            b.push[0, 1] = force
        m = w.step(p(w.observe())[0].mean, 2)[0]
        stats.append(m)
        q.append(b.q[0].clone())
        act.append(b.act[0].clone())
        if w.done.item():
            break
    z = torch.stack(stats).cpu().numpy()
    result = summary(z, 400, force)
    result["seconds"] = time.monotonic() - start
    np.savez(
        path,
        qpos=torch.stack(q).cpu().numpy(),
        act=torch.stack(act).cpu().numpy(),
        depth=z[:, 0],
        metrics=z,
        names=w.names,
        reason=result["reason"],
        knee_model=model_id(),
        hip_spacing_pct=HIP_SPACING.get(),
        force=force,
    )
    return result


def run(a):
    torch.set_num_threads(1)
    ck = load(a.source)
    p = Direct(ck["state"], 0.001)
    a.out.mkdir(exist_ok=True, parents=True)
    for case in a.cases:
        stance, pct, force = CASES[case]
        token = HIP_SPACING.set(pct)
        try:
            t = setup(400, stance)
            try:
                e = t.env
                e.reset(seed=7)
                configure(e)
                np.testing.assert_array_equal(e.session.names, ck["names"])
                w = Worlds(t, 400, 1, a.device, a.geometry)
                w.names = list(e.session.names)
            finally:
                e.close()
            for entry in a.weights:
                tag, path = entry.split("=", 1)
                r = a.out / (tag + "-" + case)
                path = Path(path)
                key = fingerprint(path)
                if r.with_suffix(".json").exists():
                    if json.loads(r.with_suffix(".json").read_text())["sha"] != key:
                        raise ValueError("changed checkpoint")
                    continue
                saved = torch.load(path, map_location="cpu", weights_only=True)
                if (
                    saved["source"] != fingerprint(a.source)
                    or saved["kind"] != "direct"
                    or saved["knee_model"] != model_id()
                ):
                    raise ValueError("wrong checkpoint")
                p.load_state_dict(saved["policy"])
                result = evaluate(
                    w, p.to(a.device).eval(), r.with_suffix(".npz"), force
                )
                result.update(
                    arm=tag, case=case, stance=stance, hip_pct=pct, force=force, sha=key
                )
                r.with_suffix(".json").write_text(json.dumps(result, indent=2))
                print(tag, case, result, flush=True)
        finally:
            HIP_SPACING.reset(token)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "geometry", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--weights", nargs="+", required=True)
    cli.add_argument("--cases", choices=list(CASES), nargs="+", default=list(CASES))
    cli.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    run(cli.parse_args())
