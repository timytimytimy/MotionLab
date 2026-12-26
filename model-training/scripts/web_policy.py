"""Local matched smoke test for synthetic lower-body references in the 438-channel PPO."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from squat_tracking import Tracker
from squat_transfer import human, open_body
from trc_ranges import violations
from whole_body_ab import Motion, row, update
from whole_body_course import reference


def combine(m, web, real):
    # Align upper-body motion by reference phase, keep quaternion and lower body from IK.
    if (
        web["provenance"].item() != "synthetic-web-ik"
        or web["reset_allowed"].item()
        or web["bar_kg"].item() != 0
        or web["goal_mm"].item() != 40
        or web["dt"].item() != 0.01
    ):
        raise ValueError("not a validated 40 mm reference")
    q = web["qpos"].copy()
    if q.ndim != 2 or q.shape[1] != m.nq or not np.isfinite(q).all():
        raise ValueError("coordinates")
    if not np.allclose(q[0], real["qpos"][0], atol=1e-6, rtol=0):
        raise ValueError("stance")
    from squat_stance import LEG

    lower = {m.joint(n + "_" + side).qposadr[0] for side in "rl" for n in LEG}
    # Exclude all knee coupling coordinates, including those which vary in the IK path.
    cols = [i for i in range(7, m.nq) if i not in lower and np.ptp(q[:, i]) < 1e-12]
    upper = real["qpos"][:, cols]
    q[:, cols] = CubicSpline(np.linspace(0, 1, len(upper)), upper)(
        np.linspace(0, 1, len(q))
    )
    if any(list(violations(m, a)) for a in q):
        raise ValueError("mixed reference range")
    return {"qpos": q, "dt": 0.01}


def run(root, clip, out):
    from squat_sampling import Episode, Skills

    torch.set_num_threads(1)
    stance = "-".join(clip.stem.split("-")[:2])
    out.mkdir(parents=True, exist_ok=False)
    with (
        np.load(root / f"stance5/{stance}.npz") as c,
        np.load(root / "squat/analysis.npz") as data,
    ):
        real = reference(c, data, 0.04)
        e, br, pi = open_body(stance=c["qpos"][0])
    with np.load(clip) as web:
        mixed = combine(e.m, web, real)
    ck = torch.load(
        root / "whole/c3/progress/800.pt", weights_only=True, map_location="cpu"
    )["policy"]
    t = SimpleNamespace(env=e, br=br, model=Tracker(pi, br.actor))
    e.close()
    e.enable_contact()
    try:

        def set_reference(ref):
            t.goals, _ = human(ref, br)
            t.motion = Motion(e.m, ref, ref)
            # Same standing state for both arms. Never write reference poses into a live episode.
            e.reset(seed=7)
            t.initial = torch.cat([row(t, 0), torch.Tensor(e.bias)[None]], 1)
            e.close()

        for arm, ref in [("human", real), ("mixed", mixed)]:
            set_reference(ref)
            policy = Skills(t, ck, False)
            opt = torch.optim.Adam(
                [v for v in policy.parameters() if v.requires_grad], lr=1e-5, eps=1e-5
            )
            rng = np.random.default_rng(7)
            live = None
            for epoch in range(2):
                left = 64
                batches = []
                while left:
                    if live is None:
                        live = Episode(t, {}, 0, rng)
                    data, reason = live.take(policy, left)
                    batches.append(data)
                    left -= len(data[0])
                    if reason:
                        live = None
                stats = update(policy, opt, batches)
                print(
                    json.dumps(dict(arm=arm, steps=64 * (epoch + 1), **stats)),
                    flush=True,
                )
            e.close()
            torch.save(policy.state_dict(), out / f"{arm}.pt")
            set_reference(real)
            ep = Episode(t, {}, 0, None, True)
            _, reason = ep.take(policy, 300)
            print(
                json.dumps(
                    dict(
                        arm=arm,
                        evaluation=True,
                        **ep.report(reason, out / f"{arm}.npz"),
                    )
                ),
                flush=True,
            )
    finally:
        e.close()


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
