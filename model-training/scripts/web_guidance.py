"""Episode-scoped teacher selection for the existing A/B/C/D sampler."""

import csv
from copy import copy

import numpy as np
import torch
from squat_transfer import human
from web_policy import combine
from whole_body_ab import Motion
from whole_body_course import reference


def with_goals(t, goals, motion):
    # The relative teacher also receives the goal at t=0. Do not leak that
    # goal into a reference-free run. The actual initial body stays identical.
    x = copy(t)
    x.initial = t.initial.clone()
    x.initial[:, 2141:2418] = goals[:1]
    x.goals = goals
    x.motion = motion
    return x


def no_reference(t):
    # A constant normalized zero, with no action phase or imitation reward.
    neutral = t.model.pi.goal_norm.mean.detach().reshape(1, 277).to(t.initial)
    return with_goals(t, neutral, None)


def pool(t, root, folder):
    with (
        np.load(root / "stance5/165-0.npz") as c,
        np.load(root / "squat/analysis.npz") as a,
    ):
        real = reference(c, a, 0.04)
    with (folder / "manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    result = {}
    for r in rows:
        key = r["clip"]
        if (
            r["accepted"] != "1"
            or not key.startswith("165-0-")
            or r["depth_mm"] != "40"
        ):
            continue
        if key not in {f"165-0-{j}-40" for j in (31, 33, 35, 37, 39)} or key in result:
            raise ValueError("unexpected Web pool key")
        if not (
            int(r["invalid_frames"]) == 0
            and 0 <= float(r["heel_error_mm"]) <= 1
            and 0 <= float(r["rotation_error_deg"]) <= 0.5
            and 0 <= float(r["depth_error_mm"]) <= 1
        ):
            raise ValueError("failed reference screen")
        with np.load(folder / (key + ".npz")) as web:
            if web["target_stance"].item() != "165-0" or len(web["qpos"]) != int(
                r["frames"]
            ):
                raise ValueError("wrong Web stance or duration")
            ref = combine(t.env.m, web, real)
        goals, _ = human(ref, t.br)
        if not torch.isfinite(goals).all():
            raise ValueError("non-finite Web goal")
        result[key] = with_goals(t, goals, Motion(t.env.m, ref, ref))
    if not result:
        raise ValueError(
            "no matched 165-0 Web references, build with web_reference.py --main"
        )
    return result


class Guidance:
    def __init__(self, t, root, folder, seed, fade):
        self.real = t
        self.web = pool(t, root, folder) if folder else {}
        self.ids = list(self.web)
        self.rng = np.random.default_rng(seed)
        self.rng.shuffle(self.ids)
        # Separate randomness from policy exploration, state sampling and
        # template order, so the control and Web arms draw the same dropouts.
        self.dropout = np.random.default_rng([seed, 41])
        self.fade = fade
        self.n = 0
        self.counts = {}

    def select(self, start, progress):
        # Alternate separately for each physical start. A global even/odd
        # split would permanently tie the reference source to the reset.
        n = self.counts.get(start, 0)
        self.counts[start] = n + 1
        if self.fade and self.dropout.random() < np.clip((progress - 0.25) / 0.5, 0, 1):
            return "none", no_reference(self.real)
        # Stagger the first rotation so a short run sees both sources.
        if not self.ids or (n + int(start in (0, 50))) % 2:
            return "human", self.real
        key = self.ids[self.n % len(self.ids)]
        self.n += 1
        return key, self.web[key]

    def begin(self, episode_cls, bank, start, rng, progress, log):
        key, t = self.select(start, progress)
        episode = episode_cls(t, bank, start, rng, True)
        if key in self.web:
            episode.phase = round(
                episode.phase * (len(t.goals) - 1) / (len(self.real.goals) - 1)
            )
        log(reference=key, phase=episode.phase, start=start, progress=progress)
        return episode
