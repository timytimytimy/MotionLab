"""Compare a verified Web command replay and a free actor on two CUDA lanes."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from lifters_corpus import admit
from lifters_direct import Direct
from lifters_env import Worlds
from squat_bank import configure
from web_body import KEY, record, verified_subject
from web_ppo import fingerprint, load, model_id, setup


@torch.no_grad()
def compare(w, policy, demo, out, metadata, horizon=300):
    w.reset()
    q, act, u, reports = [w.b.q.clone()], [w.b.act.clone()], [], []
    obs = []
    np.testing.assert_allclose(w.cond[0].cpu(), demo["context"], rtol=0, atol=1e-7)
    commands = w.b.put(demo["u"])
    finished = torch.zeros_like(w.done)
    for i in range(horizon):
        x = w.observe()
        obs.append(x)
        action = policy(x)[0].mean.clamp(0, 1)
        if i < len(commands):
            action[0] = commands[i]
        u.append(action)
        report = w.step(action)
        reports.append(report)
        q.append(w.b.q.clone())
        act.append(w.b.act.clone())
        if (i + 1) % 25 == 0:
            print(i + 1, report[:, [0, 5, 9]].tolist(), flush=True)
        finished |= w.done
        if i + 1 == len(commands):
            finished[0] = True
        if finished.all():
            break
        # Never integrate a terminal lane further. Only save its first episode.
        w.reset_lanes(finished)
    q, act, u, reports, obs = [
        torch.stack(t).cpu().numpy() for t in (q, act, u, reports, obs)
    ]
    summary = {}
    for j, name in enumerate(("commands", "actor")):
        z = reports[:, j]
        stop = np.flatnonzero((z[:, 7] != 0) | (z[:, 8] != 0) | (z[:, 9] != 1))
        n = int(stop[0]) + 1 if len(stop) else len(z)
        if j == 0:
            n = min(n, len(commands))
        z = z[:n]
        reason = (
            "invalid"
            if not z[-1, 9]
            else "fall"
            if z[-1, 7]
            else "recovered"
            if z[-1, 8]
            else "timeout"
            if n == 300
            else "incomplete"
        )
        # A rejected transition may contain NaNs. Retain the raw failure for
        # diagnosis but summarize errors only over physically accepted steps.
        valid = n - int(reason == "invalid")
        z = z[:valid]
        row = {
            "accepted": valid,
            "steps": n,
            "reason": reason,
            "peak_mm": float(z[:, 0].max()) if valid else None,
            "lock": int(z[:, 5].max()) if valid else 0,
        }
        if j == 0 and valid:
            row.update(
                q_max=float(abs(q[: valid + 1, j] - demo["qpos"][: valid + 1]).max()),
                act_max=float(
                    abs(act[: valid + 1, j] - demo["act"][: valid + 1]).max()
                ),
                depth_error_mm=float(abs(z[:, 0] - demo["depth"][:valid]).max()),
                support_changes=int((z[:, 2] != demo["metrics"][:valid, 2]).sum()),
            )
        summary[name] = row
        np.savez_compressed(
            out / (name + ".npz"),
            qpos=q[: n + 1, j],
            act=act[: n + 1, j],
            u=u[:n, j],
            metrics=reports[:n, j],
            observations=obs[:n, j],
            depth=reports[:n, j, 0],
            support=reports[:n, j, 2].astype(bool),
            reason=reason,
            **metadata,
        )
    print(json.dumps(summary), flush=True)
    (out / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


def run(a):
    torch.set_num_threads(1)
    if KEY in os.environ:
        raise ValueError("start with the baseline body")
    ck = load(a.source)
    st = torch.load(a.student, map_location="cpu", weights_only=True)
    if (
        st["kind"] != "direct"
        or st["source"] != fingerprint(a.source)
        or st["knee_model"] != model_id()
        or ck.get("observation") != "wrap64"
    ):
        raise ValueError("student mismatch")
    p = Direct(ck["state"], 0.001)
    p.load_state_dict(st["policy"])
    p.cuda().eval()
    with np.load(a.demo) as f:
        demo = dict(f)
    horizon = 300
    if a.prefix:
        # Diagnostics can use a fresh native prefix even when no full
        # demonstration has qualified. Never admit a prefix to the BC corpus.
        verified_subject(demo)
        np.testing.assert_array_equal(demo["names"], ck["names"])
        horizon = len(demo["u"])
        if (
            not 0 < horizon <= 300
            or str(demo["reason"]) not in ("running", "sequence_end")
            or str(demo["contact"]) != "mesh-normal-v2"
            or demo["metrics"].shape != (horizon, 10)
            or not (demo["metrics"][:, 9] == 1).all()
            or demo["u"].shape != (horizon, 438)
            or not np.all((demo["u"] >= 0) & (demo["u"] <= 1))
        ):
            raise ValueError("expected a valid native prefix")
        stance, goal = str(demo["stance"]), int(demo["goal_mm"])
    else:
        stance, goal, branch = admit(demo, ck["names"])
        if branch or "web_subject" not in demo:
            raise ValueError("expected a full verified Web trajectory")
    a.out.mkdir(parents=True, exist_ok=False)
    os.environ[KEY] = str(a.clip.resolve())
    try:
        t = setup(goal, stance)
        e = t.env
        try:
            e.reset(seed=7)
            configure(e)
            np.testing.assert_array_equal(e.session.names, ck["names"])
            meta = dict(
                knee_model=model_id(),
                goal_mm=goal,
                stance=stance,
                names=demo["names"],
                student=fingerprint(a.student),
                demo=fingerprint(a.demo),
                **record(e),
            )
            w = Worlds(
                t,
                goal,
                2,
                "cuda",
                a.geometry,
                a.muscle,
                not a.contact_graph,
                web_demo=demo,
            )
        finally:
            e.close()
        w.accelerate(contact_graph=a.contact_graph)
        compare(w, p, demo, a.out, meta, horizon)
    finally:
        os.environ.pop(KEY, None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "student", "clip", "demo", "out"):
        cli.add_argument(arg, type=Path)
    for arg in ("geometry", "muscle"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--contact-graph", action="store_true")
    cli.add_argument(
        "--prefix",
        action="store_true",
        help="compare an incomplete native replay for diagnosis only",
    )
    run(cli.parse_args())
