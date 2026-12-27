"""Full-episode end-to-end PPO on the depth-conditioned 438-channel BC."""

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from high_knee import check_model, model_id
from squat_sampling import Episode, hip_gap
from web_learn import Frozen, setup
from web_widths import DepthShepard
from whole_body_ab import update

AXES = ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle")


class Residual(torch.nn.Module):
    """Use frozen feature weights once per state, including during PPO updates."""

    def __init__(self, weights, noise=0.001):
        super().__init__()
        if not np.isfinite(noise) or noise <= 0:
            raise ValueError("positive exploration scale required")
        self.noise = noise
        self.register_buffer("base", weights.detach().clone())
        n, k = weights.shape
        self.head = torch.nn.Linear(k, n, bias=False, dtype=weights.dtype)
        self.value_net = torch.nn.Linear(k, 1, dtype=weights.dtype)
        self.log_shift = torch.nn.Parameter(weights.new_zeros(n))
        for p in self.parameters():
            torch.nn.init.zeros_(p)

    def forward(self, k):
        base = torch.nn.functional.linear(k, self.base)
        gain = base.abs() + 1 / base.shape[-1]
        return torch.distributions.Normal(
            base + gain * self.head(k), gain * self.log_shift.exp() * self.noise
        ), self.value_net(k).flatten()


class Trunk(torch.nn.Module):
    """Load both MuscleMimic MLPs and all complementary muscles from the clone."""

    def __init__(self, state):
        super().__init__()
        from command_actor import Actor
        from muscle_supermimic.rl.supermimic.networks import Policy

        self.pi = Policy(2141, 277, 354)
        self.hand = Actor.head(204, 62)
        self.shoulder = Actor.head(64, 22)
        for key in ("pi", "hand", "shoulder"):
            prefix = "encoder.teacher." + key + "."
            getattr(self, key).load_state_dict(
                {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
            )
        self.register_buffer("order", state["encoder.teacher.order"].clone())
        self.context = torch.nn.Linear(6, 32, bias=False)
        torch.nn.init.zeros_(self.context.weight)

    def forward(self, rows):
        x, g, h, s, c = rows.split([2141, 277, 204, 64, 6], 1)
        z = (self.pi.enc(self.pi.goal_norm(g)) + self.context(c)).tanh()
        core = self.pi.dec(torch.cat([z, self.pi.obs_norm(x)], 1))
        return torch.cat([core, self.hand(h), self.shoulder(s)], 1)[:, self.order]


class FineTune(Residual):
    """Exact BC mean at initialization, with gradients through the whole actor."""

    def __init__(self, state, noise):
        import copy

        super().__init__(state["head.weight"], noise)
        self.batch_log_check = True
        self.teacher = Trunk(state).double()
        self.anchor = copy.deepcopy(self.teacher).requires_grad_(False)
        self.head.requires_grad_(False)

    def forward(self, x):
        k = x[:, : self.base.shape[1]]
        raw = x[:, self.base.shape[1] :]
        base = torch.nn.functional.linear(k, self.base)
        gain = base.abs() + 1 / base.shape[-1]
        with torch.no_grad():
            initial = self.anchor(raw)
        delta = self.teacher(raw) - initial
        return torch.distributions.Normal(
            base + gain * 0.01 * delta, gain * self.log_shift.exp() * self.noise
        ), self.value_net(k).flatten()


class EndToEnd(Residual):
    """Direct trainable clone. Only calibration data and demonstration centers are buffers."""

    def __init__(self, state, noise):
        super().__init__(state["head.weight"], noise)
        self.batch_log_check = True
        self.teacher = Trunk(state).double()
        self.register_buffer("centers", state["centers"].detach().clone())
        with torch.no_grad():
            self.head.weight.copy_(self.base)

    def forward(self, raw):
        x = self.teacher.pi.obs_norm(raw[:, :2141])
        embedding = torch.cat([x, self.teacher(raw).tanh(), raw[:, -1:]], dim=1)
        d = torch.cdist(
            embedding, self.centers, compute_mode="donot_use_mm_for_euclid_dist"
        )
        ratio = d.amin(1, keepdim=True) / d.clamp_min(torch.finfo(d.dtype).tiny)
        w = torch.where(d == 0, 1.0, ratio.pow(4))
        k = w / w.sum(1, keepdim=True)
        mean = self.head(k)
        gain = mean.detach().abs() + 1 / mean.shape[1]
        return torch.distributions.Normal(
            mean, gain * self.log_shift.exp() * self.noise
        ), self.value_net(k.detach()).flatten()


def body_context(e, goal):
    # Reset geometry in metres. No joint targets or phase inputs.
    d = e.fk

    def dist(a, b):
        return np.linalg.norm(d.body(a).xpos - d.body(b).xpos)

    return torch.tensor(
        [
            [
                dist("calcn_r", "calcn_l"),
                dist("femur_r", "femur_l"),
                dist("femur_r", "tibia_r"),
                dist("tibia_r", "talus_r"),
                dist("pelvis", "head"),
                goal / 1000,
            ]
        ],
        dtype=torch.double,
    )


class EncodedEpisode(Episode):
    def features(self):
        x = super().features()
        if self.encoder is None:
            return torch.cat([x[:, :2686].double(), self.context], 1)
        k = self.encoder.features(x)
        if self.context is None:
            return k
        return torch.cat([k, x[:, :2686].double(), self.context], 1)


def objective(depth, speed, support, gap, asymmetry, goal, reason):
    """Bound the total shaping return. No positive per-frame survival reward."""
    frac = np.clip(depth / goal, 0, 1)
    descent = frac * np.exp(-(speed**2)) * support
    brake = frac * np.exp(-((speed / 0.2) ** 2)) * support
    reach = np.maximum.accumulate(descent)
    rise = reach * (1 - frac) * np.exp(-(speed**2)) * support
    below = np.clip(-gap / goal, 0, 1) * support

    def gain(x):
        return np.diff(np.maximum.accumulate(x), prepend=0.0)

    r = gain(descent) + gain(brake) + 2 * gain(rise) + gain(below)
    r -= ((1 - support.astype(float)) + frac * np.tanh(asymmetry)) / 300
    r[-1] += {"recovered": 8.0, "timeout": -2.0, "fall": -5.0}[reason]
    return r


def returns(rewards):
    # Undiscounted finite-horizon Monte Carlo targets (GAE gamma=lambda=1).
    return torch.from_numpy(np.cumsum(rewards[::-1])[::-1].copy())


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    check_model(ck)
    if not ck.get("conditioned") or ck.get("gaussian", True):
        raise ValueError("need a depth-conditioned Shepard clone")
    return ck


def stability(locks, slips_mm):
    # Pay for new best uninterrupted supported holds only, independent of horizon.
    hold = np.maximum.accumulate(np.asarray(locks) / 50.0)
    slip = np.maximum.accumulate(np.tanh(np.asarray(slips_mm) / 30.0))
    return np.diff(2 * hold - slip, prepend=0.0)


def sample(
    source,
    folder,
    tag,
    stance,
    goal,
    weights,
    seed,
    noise=0.001,
    balance=False,
    fast_geometry=False,
    run_spec=None,
):
    start = time.monotonic()
    if run_spec and (
        model_id() != run_spec["knee_model"]
        or fingerprint(source) != run_spec["bc_sha256"]
    ):
        raise ValueError("collector body or BC changed")
    ck = load(source)
    t = setup(goal, stance)
    try:
        e = t.env
        if ck.get("observation") == "wrap64":
            from live_feedback import PreciseMuscles, fixture

            t.br.feedback.geo = PreciseMuscles(fixture(False).compile())
        np.testing.assert_array_equal(e.session.names, ck["names"])
        state = ck["state"]
        tune = "teacher.pi.enc.0.weight" in weights
        if not np.array_equal(weights["base"], state["head.weight"].numpy()):
            raise ValueError("collector BC mismatch")
        if "centers" in weights:
            p = EndToEnd(state, noise)
            encoder = None
        else:
            encoder = DepthShepard(Frozen(t), state["centers"], goal, embedded=True)
            encoder.load_state_dict(state)
            encoder.eval()
            p = FineTune(state, noise) if tune else Residual(encoder.head.weight, noise)
        p.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
        ep = EncodedEpisode(
            t, {}, 0, None if seed is None else np.random.default_rng(seed), True
        )
        e.session.live.knee.fast_geometry = fast_geometry
        e.goal = goal / 1000
        ep.encoder = encoder
        ep.context = body_context(e, goal) if tune else None
        begin = time.monotonic()
        batch, reason = ep.take(p, 300)
        elapsed = time.monotonic() - begin
        if reason not in ("recovered", "fall", "timeout"):
            raise ValueError(reason)
        report = ep.report(reason, folder / (tag + ".npz"))
        idx = [[e.m.joint(j + "_" + s).qposadr[0] for s in "rl"] for j in AXES]
        pose = np.asarray(ep.poses)[1:]
        angles = pose[:, idx]
        diff = np.abs(angles[:, :, 0] - angles[:, :, 1])
        asym = diff.mean(1)
        k = int(np.argmax(ep.depth))
        import mujoco as mj

        d = mj.MjData(e.m)
        gaps = []
        for q in pose:
            d.qpos[:] = q
            mj.mj_kinematics(e.m, d)
            gaps.append(1000 * hip_gap(d))
        rewards = objective(
            np.array(ep.depth),
            np.array(ep.speed),
            np.array(ep.support),
            np.array(gaps),
            asym,
            goal,
            reason,
        )
        if balance:
            rewards += stability(ep.locks, ep.slips_mm)
        target = returns(rewards)
        with torch.no_grad():
            value = p(batch[0])[1]
        report["legacy_reward"] = report.pop("reward")
        report.update(
            tag=tag,
            stable=ep.peak_lock >= 50,
            noise=noise if seed is not None else 0.0,
            balance=balance,
            seed=seed,
            stance=stance,
            goal=goal,
            score=float(target[0]),
            higher_hip_mm=gaps[k],
            asym_deg=float(np.degrees(asym[k])),
            angles_deg=np.degrees(angles[k]).tolist(),
            sample_seconds=elapsed,
            total_seconds=time.monotonic() - start,
            lock=ep.peak_lock,
            fast_geometry=fast_geometry,
            retries=len(e.session.live.knee.geometry_retries),
            refinements=e.surface.refinements,
            peak_slip_mm=max(ep.slips_mm),
        )
        (folder / (tag + ".json")).write_text(json.dumps(report, indent=2))
        return report, tuple(
            v.numpy() for v in (*batch[:5], target - value, target)
        ) if seed is not None else None
    finally:
        t.env.close()


def restore_policy(p, checkpoint, fraction=1.0, run_spec=None):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    check_model(saved)
    if run_spec and "spec" in saved and saved["spec"] != run_spec:
        raise ValueError("checkpoint simulation or BC mismatch")
    if not torch.equal(saved["policy"]["base"], p.base.detach().cpu()):
        raise ValueError("BC head mismatch")
    if not 0 <= fraction <= 1:
        raise ValueError("expected a fraction in [0,1]")
    p.load_state_dict(saved["policy"])
    # The initial residual and log-scale offset are exactly zero.
    with torch.no_grad():
        if isinstance(p, (FineTune, EndToEnd)) and fraction != 1:
            raise ValueError("fraction only for residual baseline")
        p.head.weight.mul_(fraction)
        p.log_shift.mul_(fraction)
    return saved["epoch"]


def run(a):
    if a.fraction != 1 and not a.checkpoint:
        raise ValueError("fraction requires a checkpoint")
    a.end_to_end = not (a.finetune or a.frozen)
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    ck = load(a.source)
    a.out.mkdir(parents=True, exist_ok=False)
    spec = {
        "knee_model": model_id(),
        "bc_sha256": fingerprint(a.source),
        "physics": "cpu",
        "inference": "cpu",
        "fast_geometry": a.fast_geometry,
        "dt_ms": 0.5,
        "actions": 438,
        "features": "direct-clone-v1"
        if a.end_to_end
        else "full-trunk-delta-v1"
        if a.finetune
        else "frozen-depth-shepard",
    }
    manifest = dict(
        spec,
        ppo_update=None if a.evaluate_only else a.device,
        seed=a.seed,
        torch=str(torch.__version__),
        numpy=np.__version__,
        fraction=a.fraction,
    )
    print(json.dumps(manifest), flush=True)
    (a.out / "run.json").write_text(json.dumps(manifest, indent=2))
    if a.end_to_end:
        p = EndToEnd(ck["state"], a.noise)
    elif a.finetune:
        p = FineTune(ck["state"], a.noise)
    else:
        p = Residual(ck["state"]["head.weight"], a.noise)
    p.to(a.device)
    opt = torch.optim.Adam(p.parameters(), lr=1e-5, eps=1e-5)
    rng = np.random.default_rng(a.seed)
    with (
        ProcessPoolExecutor(
            max_workers=a.workers, mp_context=mp.get_context("spawn")
        ) as pool,
        (a.out / "curve.jsonl").open("x") as f,
    ):

        def collect(tasks, epoch, train):
            jobs = []
            weights = {k: v.detach().cpu().numpy() for k, v in p.state_dict().items()}
            for i, key in enumerate(tasks):
                stance, g = key.split("@")
                tag = f"{'train' if train else 'eval'}-{epoch}-{i}"
                seed = int(rng.integers(2**31)) if train else None
                jobs.append(
                    pool.submit(
                        sample,
                        a.source,
                        a.out,
                        tag,
                        stance,
                        int(g),
                        weights,
                        seed,
                        a.noise,
                        a.balance,
                        a.fast_geometry,
                        spec,
                    )
                )
            return [job.result() for job in jobs]

        if a.evaluate_only:
            epoch = (
                restore_policy(p, a.checkpoint, a.fraction, spec) if a.checkpoint else 0
            )
            for report, _ in collect(a.eval, epoch, False):
                print(json.dumps(report), flush=True)
            return
        if a.checkpoint or a.fraction != 1:
            raise ValueError("--checkpoint and --fraction require --evaluate-only")
        for epoch in range(1, a.updates + 1):
            tic = time.monotonic()
            tasks = rng.permutation(a.tasks).tolist()
            data = collect(tasks, epoch, True)
            sample_end = time.monotonic()
            batches = [
                tuple(torch.from_numpy(x).to(a.device) for x in b) for _, b in data
            ]
            prev = p.head.weight.detach().clone()
            stats = update(
                p, opt, batches, separate=a.end_to_end and not a.legacy_update
            )
            stats["head_delta_l2"] = (p.head.weight.detach() - prev).norm().item()
            print("updated", epoch, stats, flush=True)
            torch.save(
                {
                    "knee_model": model_id(),
                    "spec": spec,
                    "policy": p.state_dict(),
                    "noise": a.noise,
                    "balance": a.balance,
                    "optimizer": opt.state_dict(),
                    "tasks": tasks,
                    "epoch": epoch,
                },
                a.out / f"ppo-{epoch}.pt",
            )
            restore_policy(p, a.out / f"ppo-{epoch}.pt", run_spec=spec)
            train_end = time.monotonic()
            evals = [r for r, _ in collect(a.eval, epoch, False)]
            record = {
                "epoch": epoch,
                "update_device": a.device,
                "train": [r for r, _ in data],
                "evaluation": evals,
                "steps": sum(r["n"] for r, _ in data),
                "update": stats,
                "sample_seconds": sample_end - tic,
                "update_save_seconds": train_end - sample_end,
                "seconds": time.monotonic() - tic,
            }
            print(json.dumps(record), file=f, flush=True)
            print(
                epoch,
                record["steps"],
                stats["kl"],
                [r["reason"] for r in evals],
                flush=True,
            )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("source", type=Path)
    arg.add_argument("out", type=Path)
    arg.add_argument(
        "--ppo-device",
        "--device",
        dest="device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="PPO optimizer device. Physical rollouts use CPU.",
    )
    arg.add_argument("--evaluate-only", action="store_true")
    arg.add_argument("--checkpoint", type=Path)
    arg.add_argument("--fraction", type=float, default=1.0)
    mode = arg.add_mutually_exclusive_group()
    mode.add_argument("--finetune", action="store_true")
    mode.add_argument(
        "--end-to-end", action="store_true", help="train all actor weights (default)"
    )
    mode.add_argument("--frozen", action="store_true", help="residual baseline only")
    arg.add_argument("--legacy-update", action="store_true")
    arg.add_argument("--fast-geometry", action="store_true")
    arg.add_argument("--balance", action="store_true")
    arg.add_argument("--noise", type=float, default=0.001)
    arg.add_argument("--seed", type=int, default=7)
    arg.add_argument("--workers", type=int, default=3)
    arg.add_argument("--updates", type=int, default=2)
    arg.add_argument(
        "--tasks", nargs="+", default=["520-30@400", "520-30@380", "400-30@400"]
    )
    arg.add_argument("--eval", nargs="+", default=["520-30@400", "400-30@400"])
    run(arg.parse_args())
