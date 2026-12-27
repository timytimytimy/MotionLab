"""On-policy PPO with live episode boundaries and verified physical reset states."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from high_knee import model_id
from squat_bank import configure
from squat_course_reward import Progress
from squat_tracking import Tracker
from squat_transfer import human, open_body
from torch import nn
from torch.distributions import Normal
from whole_body_ab import JointPolicy, Motion, advantages, imitation, row, update
from whole_body_course import reference

STARTS = (30, 50, 65)


class Skills(JointPolicy):
    def __init__(self, t, ck, latent):
        super().__init__(t, True, 7)
        self.load_state_dict(ck)
        with torch.no_grad():
            self.net.log_std.zero_()
        self.latent = latent
        if latent:
            self.intent = nn.Linear(2141 + 277, 32)
            nn.init.zeros_(self.intent.weight)
            nn.init.zeros_(self.intent.bias)

    def forward(self, rows):
        m = self.teacher
        x, g, h, s, x0, g0, h0, s0, bias, z = rows.split(
            [2141, 277, 204, 64] * 2 + [438, 32], 1
        )
        features = torch.cat([m.pi.obs_norm(x), m.pi.goal_norm(g)], 1)
        code = (self.intent(features) + 0.05 * z) if self.latent else None
        prior = (bias + (m.raw(x, g, h, s, code) - m.raw(x0, g0, h0, s0))).clamp(0, 1)
        obs = torch.cat([features, h, s, prior], 1)
        correction = self.net.get_distribution(obs).distribution
        return Normal(
            prior + correction.loc, 0.01 * correction.scale
        ), self.net.predict_values(obs.detach()).flatten()


def trial(root, *, stance=None):
    e, br, pi = open_body(stance=stance)
    with (
        np.load(root / "stance5/165-0.npz") as c,
        np.load(root / "squat/analysis.npz") as a,
    ):
        ref = reference(c, a, 0.04)
    goals, _ = human(ref, br)
    t = SimpleNamespace(env=e, br=br, model=Tracker(pi, br.actor), goals=goals)
    t.motion = Motion(e.m, ref, ref)
    t.initial = torch.cat([row(t, 0), torch.Tensor(e.bias)[None]], 1)
    e.close()
    e.enable_contact()
    return t


def score(depth, v, support, threshold=30):
    # Downward motion must occur after reset. Require sustained upward motion
    # and loaded feet, so positive velocity inherited at reset cannot count.
    down = False
    braked = False
    reversed_up = False
    peak = rise = 0.0
    for i, (d, w, feet) in enumerate(zip(depth, v, support, strict=True)):
        if d >= threshold and w < -0.05 and feet:
            down = True
        if down and feet:
            peak = max(peak, d)
            rise = max(rise, peak - d)
            if abs(w) < 0.025:
                braked = True
            if (
                i >= 4
                and min(v[i - 4 : i + 1]) > 0.025
                and all(support[i - 4 : i + 1])
                and rise >= 2
            ):
                reversed_up = True
    return {"brake": braked, "reversal": reversed_up, "rise": rise}


class Scheduler:
    def __init__(self, arm, seed):
        self.arm = arm
        self.rng = np.random.default_rng(seed)
        self.n = 0
        self.attempts = np.zeros(3)
        self.failures = np.zeros(3)

    def choose(self):
        i = self.n
        self.n += 1
        if self.arm == "A" or i % 4 == 3:
            return 0
        if self.arm != "D" or i < 3:
            return STARTS[i % 4]
        weights = (1 + self.failures) / (2 + self.attempts)
        return int(self.rng.choice(STARTS, p=weights / weights.sum()))

    def observe(self, r):
        if r["start"]:
            k = STARTS.index(r["start"])
            self.attempts[k] += 1
            self.failures[k] += not (
                r["reversal"] if k < 2 else r["success"] or r["stable"]
            )


def hip_gap(d):
    # Higher side must descend too. No target orientation or reference clock.
    return max(
        d.body("femur_" + side).xpos[2] - d.body("tibia_" + side).xpos[2]
        for side in "rl"
    )


class Episode:
    def __init__(self, t, bank, start, rng, record=False):
        self.t = t
        self.start = start
        self.bank = bank
        self.rng = rng
        self.record = record
        e = t.env
        state = bank.get(start)
        self.touch = np.asarray(state["touch"]) if state else None
        e.reset(seed=7, options={"checkpoint": state["snapshot"]} if state else None)
        configure(e)
        self.phase = {0: 0, 30: 75, 50: 115, 65: 150}[start]
        self.progress = Progress(**state["progress"]) if state else Progress()
        self.steps = 0
        self.depth = []
        self.speed = []
        self.support = []
        self.rewards = []
        self.clip = 0
        self.peak_lock = 0
        self.locks = []
        self.slips_mm = []
        self.impulse_error = 0.0
        self.start_depth = 1000 * (e.z0 - e.com[2])
        if state:
            np.testing.assert_allclose(
                [self.start_depth, e.vcom[2]],
                [1000 * state["depth"], state["v"]],
                atol=1e-9,
            )
        self.pelvis = getattr(t, "pelvis_progress", False)
        if self.pelvis:
            self.initial_gap = hip_gap(e.fk)
            self.best_drop = 0.0
        self.poses = [e.fk.qpos.copy()]
        self.act = [e.session.live.drive.history[-1].copy()]
        self.z = None

    def features(self):
        if self.z is None:
            self.z = (
                torch.zeros(1, 32)
                if self.rng is None
                else torch.tensor(
                    self.rng.standard_normal((1, 32)), dtype=torch.float32
                )
            )
        return torch.cat(
            [
                row(
                    self.t,
                    self.phase + self.steps,
                    self.touch if not self.steps else None,
                ),
                self.t.initial,
                self.z,
            ],
            1,
        )

    @torch.no_grad()
    def take(self, p, budget):
        batch = []
        e = self.t.env
        for _ in range(budget):
            state = self.features()
            dist, value = p(state)
            raw = (
                dist.mean
                if self.rng is None
                else dist.mean
                + dist.scale
                * torch.tensor(self.rng.standard_normal((1, 438)), dtype=torch.float32)
            )
            u = raw.clamp(0, 1)
            _, r, end, cut, info = e.step(u[0].double().numpy() - e.bias)
            if not info["valid_transition"]:
                raise RuntimeError(info)
            self.steps += 1
            self.impulse_error = max(
                self.impulse_error, abs(float(info["momentum_error_Ns"]))
            )
            if self.steps % 10 == 0:
                self.z = None
            d = e.z0 - e.com[2]
            if info["reason"] != "fall":
                r = self.progress.reward(info, e.goal, d, e.vcom[2], e.bottom)
                if self.pelvis and info["terms"]["feet"] > 0:
                    drop = self.initial_gap - hip_gap(e.fk)
                    r += max(0.0, drop - self.best_drop) / self.initial_gap
                    self.best_drop = max(self.best_drop, drop)
                if self.t.motion is not None:
                    weight = getattr(self.t, "reference_weight", None)
                    r += (weight() if weight else 1.0) * imitation(
                        self.t.motion.measure(e.fk, self.phase + self.steps), True
                    )
            self.clip += int((raw != u).sum())
            self.depth.append(float(1000 * d))
            self.speed.append(float(e.vcom[2]))
            self.support.append(bool(info["terms"]["feet"] > 0))
            self.rewards.append(float(r))
            self.peak_lock = max(self.peak_lock, e.lock)
            self.locks.append(int(e.lock))
            self.slips_mm.append(1000 * info["slip_m"])
            if self.record:
                self.poses.append(e.fk.qpos.copy())
                self.act.append(e.session.live.drive.history[-1].copy())
            batch.append(
                (
                    state,
                    raw,
                    dist.log_prob(raw).sum(1),
                    dist.mean,
                    dist.scale,
                    value.item(),
                    float(r),
                )
            )
            if end or cut:
                break
        tail = 0 if end else p(self.features())[1].item()
        x, a, lp, mu, std, v, r = zip(*batch, strict=True)
        adv = torch.tensor(advantages(r, v, tail), dtype=torch.float32)
        data = tuple(torch.cat(z) for z in (x, a, lp, mu, std)) + (
            adv,
            adv + torch.tensor(v),
        )
        return data, info["reason"] if end or cut else None

    def report(self, reason, path):
        e = self.t.env
        k = e.session.live.knee
        if self.record:
            np.savez(
                path,
                knee_model=model_id(),
                tissue=k.tissue.history if k.tissue is not None else [],
                qpos=self.poses,
                act=self.act,
                depth=self.depth,
                speed=self.speed,
                support=self.support,
                reason=reason,
                names=e.session.names,
                start_depth=self.start_depth,
            )
        return dict(
            start=self.start,
            max_vertical_error_Ns=self.impulse_error,
            n=self.steps,
            reason=reason,
            success=reason == "recovered",
            stable=self.peak_lock >= 10,
            peak=max(self.depth),
            final=self.depth[-1],
            initial=float(self.start_depth),
            clip=self.clip / (438 * self.steps),
            reward=sum(self.rewards),
            residual=float(np.max(np.abs(np.asarray(k.rows)[:, 1]))),
            defect=float(e.surface.peak),
            work=float(sum(r[3] + r[4] for r in k.stops.contacts)),
            **score(self.depth, self.speed, self.support),
        )


def run(a):
    torch.set_num_threads(1)
    out = a.out / a.arm
    out.mkdir(parents=True)
    clock = time.monotonic()

    def log(**r):
        print(
            json.dumps(dict(arm=a.arm, seconds=time.monotonic() - clock, **r)),
            flush=True,
        )

    bank = {i: json.loads((a.bank / f"{i}.json").read_text()) for i in STARTS}
    t = trial(a.root)
    ck = torch.load(
        a.root / "whole/c3/progress/800.pt", weights_only=True, map_location="cpu"
    )["policy"]
    p = Skills(t, ck, a.arm in "CD")
    opt = torch.optim.Adam(
        [v for v in p.parameters() if v.requires_grad], lr=1e-5, eps=1e-5
    )
    rng = np.random.default_rng(a.seed)
    scheduler = Scheduler(a.arm, a.seed)
    live = None
    guidance = None
    if getattr(a, "web_pool", None) or getattr(a, "fade_reference", False):
        from web_guidance import Guidance

        guidance = Guidance(t, a.root, a.web_pool, a.seed, a.fade_reference)
    log(ready=True)
    for epoch in range(a.updates):
        batches = []
        left = a.batch
        start_reward = 0.0
        while left:
            if live is None:
                start = scheduler.choose()
                if guidance is None:
                    live = Episode(t, bank, start, rng, True)
                else:
                    progress = (epoch + 1 - left / a.batch) / a.updates
                    live = guidance.begin(Episode, bank, start, rng, progress, log)
            data, reason = live.take(p, left)
            start_reward += sum(live.rewards[-len(data[0]) :])
            batches.append(data)
            left -= len(data[0])
            if reason:
                report = live.report(reason, out / f"train-{scheduler.n}.npz")
                scheduler.observe(report)
                log(train=epoch, **report)
                live = None
        report = update(p, opt, batches)
        if epoch == 7:
            torch.save(p.state_dict(), out / "half.pt")
        log(
            decisions=(epoch + 1) * a.batch,
            mean_reward=start_reward / a.batch,
            continued=live.steps if live else 0,
            **report,
        )
    if live:
        log(partial=True, **live.report("budget", out / f"train-{scheduler.n}.npz"))
    t.env.close()
    torch.save(p.state_dict(), out / "final.pt")
    p.load_state_dict(torch.load(out / "final.pt", weights_only=True))
    for start in (0, 50):
        episode = Episode(t, bank, start, None, True)
        _, reason = episode.take(p, 300)
        log(evaluation=start, **episode.report(reason, out / f"eval-{start}.npz"))
    if getattr(a, "no_reference_eval", False):
        from web_guidance import no_reference

        episode = Episode(no_reference(t), bank, 0, None, True)
        _, reason = episode.take(p, 300)
        log(unassisted=True, **episode.report(reason, out / "no-reference.npz"))
    t.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "out", "bank"):
        parser.add_argument(name, type=Path)
    parser.add_argument("arm", choices=list("ABCD"))
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--web-pool", type=Path)
    parser.add_argument("--fade-reference", action="store_true")
    parser.add_argument("--no-reference-eval", action="store_true")
    run(parser.parse_args())
