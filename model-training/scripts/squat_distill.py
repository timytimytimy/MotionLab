"""Offline physical demonstrations, state-only cloning and on-policy refinement."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from high_knee import model_id
from squat_sampling import Episode, Skills, trial
from web_body import record as body_record
from whole_body_ab import update


def stance_pose(root, stance):
    if stance == "native":
        return None
    if stance not in {"280-15", "280-30", "400-15", "400-30", "520-15", "520-30"}:
        raise ValueError("unsupported stance")
    with np.load(root / f"stance5/{stance}.npz") as f:
        return f["qpos"][0].copy()


def setup(root, stance="native"):
    t = trial(root, stance=stance_pose(root, stance))
    t.stance = stance
    # No clock or changing reference at inference. Fix both teacher goal inputs.
    t.goals = t.model.pi.goal_norm.mean.detach().reshape(1, 277).to(t.initial)
    t.initial[:, 2141:2418] = t.goals
    t.motion = None
    return t


def begin(t, rng=None):
    ep = Episode(t, {}, 0, rng, True)
    t.env.goal = getattr(t, "depth_mm", 60) / 1000
    return ep


@torch.no_grad()
def simulate(t, u, path, *, pulse=None, student=None):
    if (
        u.ndim != 2
        or u.shape[1] != 438
        or len(u) == 0
        or not np.all((0 <= u) & (u <= 1))
    ):
        raise ValueError("excitation")
    ep = begin(t)
    e = t.env
    if pulse is not None:
        e.session.live.knee.test_push = pulse
    physical = []
    extra = {}
    if hasattr(e.session.cache["reset"][1], "web_ratio"):
        from web_ppo import body_context

        extra["context"] = body_context(e, t.depth_mm)[0].numpy()
    if hasattr(t, "reset_pose"):
        np.testing.assert_allclose(t.reset_pose, e.fk.qpos, atol=1e-7, rtol=0)
    x = []
    peak = 0
    if not e.hard_contact or e.action_map == "quadratic":
        raise ValueError("expected native linear excitation interface")
    metrics = []
    if student:
        u = np.vstack([u, np.zeros((e.horizon - len(u), 438))])
    for i, command in enumerate(u):
        x.append(ep.features()[0])
        if "context" in extra:
            physical.append(t.br.measured[0].clone())
        if student and i >= student[0]:
            command[:] = student[1](x[-1], extra["context"])
        _, _, end, cut, info = e.step(command.astype(float) - e.bias)
        if not info["valid_transition"]:
            raise RuntimeError(info)
        ep.steps += 1
        ep.depth.append(float(1000 * (e.z0 - e.com[2])))
        ep.poses.append(e.fk.qpos.copy())
        ep.act.append(e.session.live.drive.history[-1].copy())
        peak = max(peak, e.lock)
        if "context" in extra:
            q = e.fk
            asym = np.mean(
                [
                    abs(q.joint(j + "_r").qpos[0] - q.joint(j + "_l").qpos[0])
                    for j in ("hip_flexion", "knee_angle", "ankle_angle")
                ]
            )
            metrics.append(
                [
                    ep.depth[-1],
                    e.vcom[2],
                    info["terms"]["feet"] > 0,
                    min(info["rib_gap_mm"]),
                    asym,
                    e.lock,
                    1000 * info["slip_m"],
                    info["reason"] == "fall",
                    info["success"],
                    True,
                ]
            )
        if end or cut:
            break
    reason = info["reason"] or "sequence_end"
    n = len(x)
    r = {
        "reason": reason,
        "n": n,
        "bottom": bool(e.bottom),
        "peak": max(ep.depth),
        "final": ep.depth[-1],
        "lock": peak,
    }
    if path is not None:
        if physical:
            extra["metrics"] = np.array(metrics)
            extra["physical"] = torch.stack(physical).numpy()
        np.savez(
            path,
            knee_model=model_id(),
            **body_record(e),
            **extra,
            tissue=e.session.live.knee.tissue.history
            if e.session.live.knee.tissue is not None
            else [],
            x=torch.stack(x).numpy(),
            u=u[:n],
            qpos=ep.poses,
            act=ep.act,
            depth=ep.depth,
            names=e.session.names,
            reason=reason,
            goal_mm=t.depth_mm,
            stance=t.stance,
            lock=peak,
            contact="mesh-normal-v2",
        )
    return r


def perturb(seed, weights):
    # Time-local gains on learned principal directions of demonstrated excitation.
    center = seed.mean(0)
    _, _, basis = np.linalg.svd(seed - center, full_matrices=False)
    basis = basis[: weights.shape[1]]
    phase = np.linspace(0, 1, len(seed))
    gain = np.stack(
        [np.interp(phase, np.linspace(0, 1, len(col)), col) for col in weights.T], 1
    )
    return np.clip(seed + (((seed - center) @ basis.T) * gain) @ basis, 0, 1).astype(
        np.float32
    )


def search(t, a, log):
    if (a.out / "selected.txt").exists():
        raise FileExistsError("use a new search directory")
    with np.load(a.out / "original.npz") as f:
        seed = np.pad(f["u"], ((0, 30), (0, 0)), mode="edge")
    rng = np.random.default_rng(7)
    mean = np.zeros((4, 4))
    scale = np.full_like(mean, 0.015)
    best = None
    for generation in range(2):
        candidates = [mean] + [rng.normal(mean, scale) for _ in range(3)]
        scores = []
        for i, w in enumerate(candidates):
            seq = perturb(seed, w)
            name = f"cem-{generation}-{i}"
            r = simulate(t, seq, a.out / (name + ".npz"))
            # Lexicographic success and stable duration before efficiency.
            key = (
                r["reason"] == "recovered",
                r["lock"],
                -abs(r["final"]),
                -abs(r["peak"] - 60),
            )
            log(stage=name, **r)
            scores.append(key)
            if best is None or key > best[0]:
                best = key, name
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
    if not best[0][0]:
        log(selected=None, reason="no verified CEM candidate")
        return
    with np.load(a.out / (best[1] + ".npz")) as candidate:
        check = simulate(t, candidate["u"], a.out / "verified.npz")
    if check["reason"] != "recovered":
        raise ValueError("independent replay failed")
    (a.out / "selected.txt").write_text("verified")
    log(selected=best[1])


class Student(torch.nn.Module):
    """RBF regression on frozen policy features. No trajectory index as input."""

    def __init__(self, encoder, rows, per_center=False, *, embedded=False):
        super().__init__()
        self.per_center = per_center
        self.encoder = encoder.requires_grad_(False)
        emb = rows if embedded else self.embed(rows)
        self.register_buffer("centers", emb)
        distance = torch.cdist(emb, emb, compute_mode="donot_use_mm_for_euclid_dist")
        width = distance.fill_diagonal_(torch.inf).amin(1)
        if not torch.isfinite(width).all() or width.min() <= 0:
            raise ValueError("ambiguous training states")
        self.register_buffer("width", width)
        self.head = torch.nn.Linear(len(rows), 438, bias=False, dtype=torch.float64)
        self.value_net = torch.nn.Linear(len(rows), 1, dtype=torch.float64)
        torch.nn.init.zeros_(self.value_net.weight)
        torch.nn.init.zeros_(self.value_net.bias)
        self.log_shift = torch.nn.Parameter(torch.zeros(438, dtype=torch.float64))

    @torch.no_grad()
    def embed(self, rows):
        # Encode each physical observation independently, including the frozen
        # MuscleMimic decoder response. Exclude phase, reference and random codes.
        y = self.encoder.teacher.pi.obs_norm(rows[:, :2141])
        f = self.encoder(rows)[0].mean
        return torch.cat([y, f], 1).double()

    def features(self, rows):
        d = torch.cdist(
            self.embed(rows), self.centers, compute_mode="donot_use_mm_for_euclid_dist"
        )
        # A wide isolated prototype can win even when a much closer state
        # exists. Use a common local bandwidth for all candidates of a query.
        width = self.width if self.per_center else self.width[d.argmin(1, keepdim=True)]
        return torch.softmax(-2 * (d / width).square(), 1)

    @torch.no_grad()
    def fit(self, rows, target):
        k = self.features(rows)
        coeff = torch.linalg.solve(
            k.T @ k + 1.0e-10 * torch.eye(len(k), dtype=k.dtype), k.T @ target
        )
        self.head.weight.copy_(coeff.T)
        return float((self.head(k) - target).square().mean().sqrt())

    def forward(self, rows):
        k = self.features(rows)
        return torch.distributions.Normal(
            self.head(k), self.log_shift.exp() * 0.001
        ), self.value_net(k).flatten()


def evaluate(t, p, path):
    ep = begin(t)
    _, reason = ep.take(p, 300)
    return ep.report(reason, path)


class Fade:
    def __init__(self, steps):
        self.steps = steps
        self.i = 0

    def __call__(self):
        w = max(0, 1 - self.i / max(1, self.steps - 1))
        self.i += 1
        return w


def experiment(t, a, log):
    ck = torch.load(
        a.root / "whole/c3/progress/800.pt", weights_only=True, map_location="cpu"
    )
    model = Skills(t, ck["policy"], False)
    if a.stage == "before":
        log(stage="before", **evaluate(t, model, a.out / "before.npz"))
        return
    demo = a.out / "teacher.npz"
    if a.use_cem:
        if (a.out / "selected.txt").read_text().strip() != "verified":
            raise ValueError("missing independent verification")
        demo = a.out / "verified.npz"
    with np.load(demo) as f:
        np.testing.assert_array_equal(f["names"], t.env.session.names)
        if (
            str(f["stance"]) != t.stance
            or int(f["goal_mm"]) != a.depth
            or max(f["depth"]) < a.depth
        ):
            raise ValueError("demonstration task mismatch")
        if str(f["contact"]) != "mesh-normal-v2" or int(f["lock"]) < 50:
            raise ValueError("invalid physical demonstration")
        if str(f["reason"]) != "recovered":
            raise ValueError("not successful")
        x = torch.from_numpy(f["x"])
        u = torch.from_numpy(f["u"]).double()
        if (
            u.shape != (len(x), 438)
            or len(x) != len(f["depth"])
            or not torch.isfinite(x).all()
            or not ((0 <= u) & (u <= 1)).all()
        ):
            raise ValueError("invalid supervision")
    p = Student(model, x, a.per_center)
    if a.stage == "midpoint":
        p.load_state_dict(torch.load(a.out / "step80.pt", weights_only=True))
        log(stage="midpoint", decisions=80, **evaluate(t, p, a.out / "midpoint.npz"))
        return
    if a.stage == "pulse":
        from dip_evaluate import TorsoPulse

        for policy in ("ppo", "bc"):
            p.load_state_dict(torch.load(a.out / (policy + ".pt"), weights_only=True))
            for force in (3, -3):
                ep = begin(t)
                pulse = TorsoPulse(force, 310)
                t.env.session.live.knee.test_push = pulse
                _, reason = ep.take(p, 300)
                log(
                    stage="pulse",
                    model=policy,
                    impulse=float(pulse.impulse),
                    **ep.report(reason, a.out / f"pulse-{policy}-{force}.npz"),
                )
        return
    err = p.fit(x, u)
    log(stage="fit", rmse=err)
    torch.save(p.state_dict(), a.out / "bc.pt")
    log(stage="bc", **evaluate(t, p, a.out / "bc.npz"))
    rng = np.random.default_rng(7)
    opt = torch.optim.Adam(
        [w for w in p.parameters() if w.requires_grad], lr=1e-5, eps=1e-5
    )
    live = None
    if a.fade:
        from whole_body_ab import Motion

        with np.load(a.fade) as f:
            if (
                str(f["target_stance"]) != t.stance
                or int(f["goal_mm"]) != a.depth
                or f["bar_kg"]
                or f["reset_allowed"]
                or f["dt"] != 0.01
            ):
                raise ValueError("reference mismatch")
            t.motion = Motion(t.env.m, f, f)
            t.reference_weight = Fade(80)
    trace = []
    for epoch in range(a.updates):
        left = 80
        batches = []
        while left:
            if live is None:
                live = begin(t, rng)
            offset = live.steps
            data, reason = live.take(p, left)
            trace.extend(
                zip(
                    live.depth[offset:],
                    live.rewards[offset:],
                    live.speed[offset:],
                    live.support[offset:],
                    strict=True,
                )
            )
            batches.append(data)
            left -= len(data[0])
            if reason:
                log(stage="noisy", **live.report(reason, a.out / f"train-{epoch}.npz"))
                live = None
        log(
            stage="ppo",
            decisions=80 * (epoch + 1),
            mean_reward=float(np.mean([r[1] for r in trace[-80:]])),
            **update(p, opt, batches),
        )
        if epoch == 0:
            t.motion = None
            torch.save(p.state_dict(), a.out / "step80.pt")
    np.savetxt(
        a.out / "training.csv",
        trace,
        delimiter=",",
        header="depth_mm,reward,vz_m_s,supported",
        comments="",
    )
    t.env.close()
    torch.save(p.state_dict(), a.out / "ppo.pt")
    p.load_state_dict(torch.load(a.out / "ppo.pt", weights_only=True))
    log(stage="after", **evaluate(t, p, a.out / "after.npz"))


def main(a):
    torch.set_num_threads(1)
    start = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)

    def log(**kw):
        print(json.dumps(dict(seconds=time.monotonic() - start, **kw)), flush=True)

    if a.stage == "view":
        from explore_replay import frames
        from squat_view import BLUE, GOLD, GREY, TEAL, video
        from whole_body_replay import renderer

        with np.load(a.out / "teacher.npz") as f:
            names = f["names"]
        columns = [
            ("teacher", "教师兴奋重放", TEAL),
            ("before", "模仿前", GREY),
            ("bc", "状态模仿", BLUE),
            ("after", "模仿 + PPO", GOLD),
        ]
        with renderer(names) as scene:
            video(
                a.out / "distill.mp4",
                frames(
                    scene,
                    a.out,
                    names,
                    columns,
                    [(None, "三阶段实验", "60 mm  /  徒手")],
                    60,
                ),
            )
        return
    t = setup(a.root, a.stance)
    t.depth_mm = a.depth
    try:
        if a.stage == "demo":
            with np.load(a.root / "whole/p0032-60-0-0.5.npz") as ref:
                np.testing.assert_array_equal(ref["names"], t.env.session.names)
                u = ref["obs"][1:, 709:1147].copy()
            log(stage="replay", **simulate(t, u, a.out / "original.npz"))
        elif a.stage == "verify":
            with np.load(a.out / f"feedback/p0032-{a.depth}-0-0.5.npz") as f:
                np.testing.assert_array_equal(f["names"], t.env.session.names)
                if not f["hard_contact"].item():
                    raise ValueError("wrong contact")
                u = f["excitation"]
            r = simulate(t, u, a.out / "teacher.npz")
            log(stage="teacher", **r)
            if r["reason"] != "recovered":
                raise RuntimeError("failed replay")
        elif a.stage == "cem":
            search(t, a, log)
        else:
            experiment(t, a, log)
    finally:
        t.env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "stage",
        choices=[
            "demo",
            "cem",
            "verify",
            "before",
            "clone",
            "view",
            "pulse",
            "midpoint",
        ],
    )
    p.add_argument("--depth", type=int, choices=[40, 60], default=60)
    p.add_argument("--fade", type=Path)
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--stance", default="native")
    p.add_argument("--use-cem", action="store_true")
    p.add_argument("--per-center", action="store_true")
    args = p.parse_args()
    if args.updates < 1 or (args.depth != 60 and args.stage in ("demo", "cem", "view")):
        p.error("invalid budget or legacy stage depth")
    main(args)
