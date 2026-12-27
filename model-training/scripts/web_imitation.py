"""On-policy native experiment. The Web clip is a reward source only."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from high_knee import check_model, model_id
from lifters_direct import Direct
from lifters_rebase import direct_input
from lifters_stream import gae, optimize, reward
from live_feedback import PreciseMuscles, fixture
from squat_distill import begin
from squat_sampling import hip_gap
from web_body import KEY, record
from web_learn import setup
from web_ppo import AXES, body_context, fingerprint, load

# Sagittal leg coordination, lateral/axial freedom, spine and arm balance.
JOINTS = (
    [j + "_" + s for j in AXES for s in "rl"]
    + ["flex_extension"]
    + [j + "_" + s for j in ("elbow_flex", "elv_angle", "shoulder_elv") for s in "rl"]
)


def similarity(q, v, depth, target_q, target_v, target_depth):
    # Average each group separately so that arm motion cannot dominate the legs.
    pose = np.exp(-0.5 * ((q - target_q) / 0.45) ** 2)
    speed = np.exp(-0.5 * ((v - target_v) / 2.0) ** 2)
    pose = 0.7 * pose[:10].mean() + 0.15 * pose[10] + 0.15 * pose[11:].mean()
    return (
        0.5 * pose
        + 0.2 * speed.mean()
        + 0.3 * np.exp(-0.5 * ((depth - target_depth) / 80) ** 2)
    )


class Reference:
    def __init__(self, file, e, stance, goal, clip):
        self.q = [e.m.joint(k).qposadr[0] for k in JOINTS]
        self.v = [e.m.joint(k).dofadr[0] for k in JOINTS]
        with np.load(file) as f:
            check_model(f)
            if (
                str(f["target_stance"]) != stance
                or str(f["clip_sha256"]) != fingerprint(clip)
                or f["goal_mm"] != goal
                or str(f["provenance"]) != "synthetic-web-ik"
                or f["dt"] != 0.01
                or f["bar_kg"]
                or f["reset_allowed"]
            ):
                raise ValueError("wrong reference")
            # Read no controls, no muscle targets and no saved simulator state.
            self.pose = f["qpos"][:, self.q]
            self.speed = f["qvel"][:, self.v]
            self.depth = 1000 * (f["com"][0, 2] - f["com"][:, 2])
        if (
            self.pose.shape != self.speed.shape
            or len(self.depth) != len(self.pose)
            or not all(
                np.isfinite(x).all() for x in (self.pose, self.speed, self.depth)
            )
            or abs(self.depth.max() - goal) > 1
            or abs(self.depth[-1]) > 10
        ):
            raise ValueError("incomplete Web reference")

    def score(self, e, age, depth):
        i = min(age, len(self.pose) - 1)
        return similarity(
            e.fk.qpos[self.q],
            e.fk.qvel[self.v],
            depth,
            self.pose[i],
            self.speed[i],
            self.depth[i],
        )


def weights(index, count, arm):
    if arm == "task":
        return 0.0
    return max(0.0, 1 - index / max(1, count - 1))


def flexion_metrics(m, poses, depth, support):
    """Support can persist during a rearward fall. Report actual flexion separately."""
    keys = ("hip_flexion", "knee_angle")
    ids = [[m.joint(k + "_" + side).qposadr[0] for side in "rl"] for k in keys]
    angles = np.rad2deg(np.asarray(poses)[:, ids]).mean(axis=2)
    supported = np.asarray(support, dtype=bool)
    peak = 1 + int(np.argmax(np.where(supported, depth, -np.inf)))
    result = {}
    for j, joint in enumerate(("hip", "knee")):
        result[joint + "_start_deg"] = float(angles[0, j])
        result[joint + "_gain_deg"] = float(angles[:, j].max() - angles[0, j])
        result[joint + "_at_peak_deg"] = (
            float(angles[peak, j]) if supported.any() else None
        )
    return result


class Native:
    def __init__(self, t, geometry, *, progress_every=0):
        self.progress_every = progress_every
        self.t = t
        self.e = t.env
        self.geometry = geometry
        self.reset()

    def reset(self):
        self.history = None
        self.ep = begin(self.t)
        self.context = body_context(self.e, self.t.depth_mm)
        self.hist = torch.zeros(1, 6, dtype=torch.double)
        self.x = self.read()

    def read(self):
        return direct_input(self.ep.features(), self.context, geometry=self.geometry)

    @torch.no_grad()
    def collect(self, p, length, alpha, ref=None, replay=None):
        e = self.e
        evaluate = replay is not None
        rows = []
        events = []
        progress = []
        if evaluate:
            q = [e.fk.qpos.copy()]
            act = [e.bias.copy()]
            commands = []
        started = time.monotonic()
        device = next(p.parameters()).device
        explore = not evaluate and hasattr(p, "encode_history")
        for i in range(length):
            current = self.x.to(device)
            x = p.encode_history(current, self.history) if explore else current
            d, v = p(x)
            raw = d.mean if evaluate else d.sample()
            if explore:
                self.history = (current, raw)
            cmd = p.decode_action(raw) if explore else raw
            u = cmd[0].clamp(0, 1).cpu().numpy()
            _, _, end, cut, info = e.step(u - e.bias)
            if not info["valid_transition"]:
                raise RuntimeError(("invalid physics, batch rejected", info))
            self.ep.steps += 1
            depth = 1000 * (e.z0 - e.com[2])
            support = info["terms"]["feet"] > 0
            if self.progress_every and (i + 1) % self.progress_every == 0:
                print(
                    json.dumps(
                        {
                            "collected": i + 1,
                            "episode_step": self.ep.steps,
                            "depth_mm": float(depth),
                            "supported": bool(support),
                            "elapsed_s": time.monotonic() - started,
                        }
                    ),
                    flush=True,
                )
            asym = np.mean(
                [
                    abs(e.fk.joint(k + "_r").qpos[0] - e.fk.joint(k + "_l").qpos[0])
                    for k in AXES
                ]
            )
            report = torch.tensor(
                [
                    [
                        depth,
                        e.vcom[2],
                        support,
                        1000 * hip_gap(e.fk),
                        asym,
                        e.lock,
                        1000 * info["slip_m"],
                        info["reason"] == "fall",
                        info["success"],
                        True,
                    ]
                ],
                dtype=torch.double,
            )
            base, self.hist = reward(
                report, self.hist, self.t.depth_mm, torch.tensor([cut])
            )
            match = ref.score(e, self.ep.steps, depth) if ref is not None else 0.0
            # Limited shaping, no survival bonus for standing at the initial pose.
            bonus = alpha * (match - 1) * 4 / len(ref.depth) if ref is not None else 0.0
            rows.append(
                (
                    x,
                    raw,
                    d.log_prob(raw).sum(1),
                    d.mean,
                    d.scale,
                    v,
                    base + bonus,
                    torch.tensor([end or cut]),
                )
            )
            progress.append(
                [depth, support, match, base.item(), bonus, e.lock, e.bottom]
            )
            if evaluate:
                q.append(e.fk.qpos.copy())
                act.append(e.session.live.drive.history[-1].copy())
                commands.append(u)
            if end or cut:
                events.append(info["reason"])
                if evaluate:
                    break
                self.reset()
            else:
                self.x = self.read()
        z = np.asarray(progress)
        result = {
            "n": len(z),
            "events": events,
            "peak_supported_mm": float(
                z[:, 0].max(where=z[:, 1].astype(bool), initial=0)
            ),
            "peak_mm": float(z[:, 0].max()),
            "bottom": bool(z[:, 6].any()),
            "lock": int(z[:, 5].max()),
            "task": float(z[:, 3].sum()),
            "imitation": float(z[:, 4].sum()),
            "alpha": alpha,
        }
        if evaluate:
            if not events:
                raise ValueError("incomplete evaluation")
            result.update(flexion_metrics(e.m, q, z[:, 0], z[:, 1]))
            np.savez(
                replay,
                knee_model=model_id(),
                **record(e),
                observations=torch.cat([row[0] for row in rows]).cpu().numpy(),
                qpos=q,
                act=act,
                u=commands,
                depth=z[:, 0],
                support=z[:, 1],
                reason=events[-1],
                names=e.session.names,
                goal_mm=self.t.depth_mm,
                stance=self.t.stance,
            )
            return result, None
        x, a, lp, mu, sig, val, r, done = map(torch.cat, zip(*rows, strict=True))
        # The native integrator and rewards live on the host. Keep the
        # distribution and its likelihood on one device throughout PPO.
        r, done = r.to(device), done.to(device)
        adv, targets = gae(
            r, torch.cat([val, p(self.x.to(device))[1]]), done, torch.ones_like(done)
        )
        return result, (x, a, lp, mu, sig, adv, targets)


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    if KEY in os.environ or a.chunks < 1 or a.length < 2:
        raise ValueError("start with the original BC body and positive budget")
    if a.arm == "web" and (not a.reference or a.chunks < 2):
        raise ValueError(
            "Web arm requires a matching IK clip and at least two chunks to fade"
        )
    if a.arm == "evaluate" and a.reference is not None:
        raise ValueError("evaluation must be reference-free")
    a.out.mkdir(parents=True, exist_ok=False)
    ck = load(a.source)
    student = torch.load(a.student, map_location="cpu", weights_only=True)
    if (
        student["kind"] != "direct"
        or student["source"] != fingerprint(a.source)
        or student["knee_model"] != model_id()
        or ck.get("observation") != "wrap64"
    ):
        raise ValueError("BC lineage")
    if a.arm == "evaluate" or a.exploration == "A":
        p = Direct(ck["state"], 0.001)
    else:
        from muscle_exploration import Exploring, directions

        axes = (
            directions(a.demos, ck["names"], student.get("lineage", []))
            if a.exploration == "D"
            else None
        )
        p = Exploring(ck["state"], a.exploration, a.sigma, axes)
    p.load_state_dict(student["policy"])
    p.to(a.policy_device)
    m = fixture(False).compile()
    geometry = m, PreciseMuscles(m)
    if str(a.clip) == "-":
        if a.arm != "evaluate":
            raise ValueError("stock controls are evaluation only")
    else:
        os.environ[KEY] = str(a.clip.resolve())
    t = None
    try:
        t = setup(a.goal, a.stance)
        if a.controls:
            from web_body import write_controls

            if a.arm != "evaluate" or KEY in os.environ:
                raise ValueError("generate controls from stock evaluation only")
            write_controls(t.env.session.cache["reset"][1], a.controls, a.out)
        np.testing.assert_array_equal(t.env.session.names, ck["names"])
        stream = Native(t, geometry, progress_every=a.progress_every)
        if a.arm == "evaluate":
            print(
                json.dumps(
                    stream.collect(p.eval(), 300, 0, replay=a.out / "evaluation.npz")[0]
                ),
                flush=True,
            )
            return
        ref = (
            Reference(a.reference, t.env, a.stance, a.goal, a.clip)
            if a.arm == "web"
            else None
        )
        lineage = {
            "body": model_id(),
            "student": fingerprint(a.student),
            "physics": "native-cpu",
            "policy_device": a.policy_device,
            "seed": a.seed,
            "goal": a.goal,
            "stance": a.stance,
            "arm": a.arm,
            "exploration": a.exploration,
            "sigma": a.sigma if a.exploration != "A" else None,
            "basis_sources": [fingerprint(path) for path in a.demos]
            if a.exploration == "D"
            else [],
            "chunks": a.chunks,
            "length": a.length,
            "source": fingerprint(a.source),
            "clip": fingerprint(a.clip),
            "reference": fingerprint(a.reference) if ref else None,
        }
        (a.out / "run.json").write_text(json.dumps(lineage, indent=2))
        opt = torch.optim.Adam(p.parameters(), lr=1e-5, eps=1e-5)
        torch.manual_seed(a.seed)
        for i in range(a.chunks):
            start = time.monotonic()
            alpha = weights(i, a.chunks, a.arm)
            report, data = stream.collect(p, a.length, alpha, ref if alpha else None)
            report.update(
                optimize(p, opt, data, 3, 32, a.seed + i),
                chunk=i + 1,
                seconds=time.monotonic() - start,
            )
            print(json.dumps(report), flush=True)
            with (a.out / "curve.jsonl").open("a") as f:
                print(json.dumps(report), file=f)
        path = a.out / "policy.pt"
        torch.save(
            {
                "kind": "direct",
                "knee_model": student["knee_model"],
                "source": student["source"],
                "policy": p.state_dict(),
                "experiment": lineage,
            },
            path,
        )
        p.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)["policy"]
        )
        stream.reset()
        print(
            json.dumps(
                stream.collect(p.eval(), 300, 0, replay=a.out / "evaluation.npz")[0]
            ),
            flush=True,
        )
    finally:
        os.environ.pop(KEY, None)
        if t is not None:
            t.env.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "student", "clip", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--reference", type=Path)
    cli.add_argument(
        "--policy-device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="policy and optimizer only, native physics remains on CPU",
    )
    cli.add_argument(
        "--controls",
        type=Path,
        help="Web subject for stock evaluation ablations (clip -)",
    )
    cli.add_argument("--exploration", choices=list("ABCD"), default="A")
    cli.add_argument("--sigma", type=float, default=0.01)
    cli.add_argument("--demos", type=Path, nargs="+", default=[])
    cli.add_argument("--arm", choices=("task", "web", "evaluate"), required=True)
    cli.add_argument("--goal", type=int, default=400)
    cli.add_argument("--stance", default="520-30")
    cli.add_argument("--seed", type=int, default=7)
    cli.add_argument("--length", type=int, default=128)
    cli.add_argument(
        "--progress-every",
        type=int,
        default=0,
        help="emit sampling progress every N decisions",
    )
    cli.add_argument("--chunks", type=int, default=4)
    run(cli.parse_args())
