"""Reintegrate search hits from standing. These replays are not policy successes."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from motionlab.body.physics import model
from motionlab.evaluation import first_violation
from motionlab.experiments.studies._shared.depth_search import Descent, paired_search
from motionlab.experiments.studies._shared.environment import Batch
from motionlab.experiments.studies._shared.network import Agent, synergy
from motionlab.experiments.studies._shared.optim import assess
from motionlab.experiments.studies._shared.replay import Attempt, replay
from motionlab.experiments.studies._shared.tracking import save


class RecordedPrefix:
    def __init__(self, actor, actions):
        self.actor, self.actions, self.t = actor, actions, 0

    def __call__(self, x):
        if self.t == len(self.actions):
            return self.actor(x)
        self.t += 1
        return (self.actions[self.t - 1 : self.t],)


@torch.no_grad()
def reproduce(out, paths):
    out.mkdir(exist_ok=True, parents=True)
    rows, searches = [], []
    m = model()
    for path in paths:
        with (path / "search.csv").open() as f:
            records = list(csv.DictReader(f))
        searches.extend(records)
        hits = [r for r in records if int(r["better_turn"])]
        if not hits:
            continue
        seed = int(records[0]["seed"])
        raw = dict(np.load(path / "web.npz"))
        net = Agent(synergy(m, raw["stand"]))
        net.load_state_dict(
            torch.load(path / "initial.pt", map_location="cpu", weights_only=True)
        )
        net.eval()
        track = Descent(m, raw, seed)
        track.scan(net)
        env = Batch(m, raw, seed, n=9)
        for level, goal in sorted({(int(r["level"]), int(r["goal_mm"])) for r in hits}):
            root = next(x for x in track.roots[level] if x.start["goal"] == goal)
            lane = int(np.flatnonzero(track.goals == goal)[0])
            index = int(root.start["age"])
            before = torch.stack(track.commands)[:index, lane]
            capture = {}
            list(
                paired_search(
                    net, env, root, seed * 1000000 + goal * 1000 + level, capture
                )
            )
            expected = {
                (r["method"], int(r["round"]))
                for r in hits
                if int(r["level"]) == level and int(r["goal_mm"]) == goal
            }
            if set(capture) != expected:
                raise ValueError("Search did not reproduce")
            for (mode, j), (actions, observed) in capture.items():
                tag = f"{seed}_{goal}_{level}_{mode}_{j}"
                policy = RecordedPrefix(net, torch.cat([before, actions]))
                result = assess(policy, m, raw, goal, out, tag)
                with np.load(out / (tag + ".npz")) as run:
                    step, cause = first_violation(run["metrics"], run["loads"])
                    z = run["metrics"][: result["prefix"], 2]
                    loads = run["loads"][len(z) - 1, :, :2].mean(0)
                    end = index + len(actions)
                    np.testing.assert_allclose(
                        [z[index - 1], z[end - 1]],
                        [root.depth, observed["depth_320"]],
                        atol=1e-6,
                        rtol=0,
                    )
                    peak = int(np.argmax(z[:end]))
                    ext = run["joints"][peak, 1::3] - run["joints"][end - 1, 1::3]
                    rows.append(
                        {
                            "tag": tag,
                            "seed": seed,
                            "goal_mm": goal,
                            "level": level,
                            "method": mode,
                            "round": j,
                            "start_ms": index * 10,
                            "start_mm": root.depth,
                            "peak_mm": z[peak],
                            "at_320_mm": z[end - 1],
                            "rise_mm": z[peak] - z[end - 1],
                            "min_knee_extension_deg": ext.min(),
                            "valid_after_320_ms": (len(z) - end) * 10,
                            "complete": result["reached"],
                            "first_event": cause,
                            "event_ms": step * 2 if cause else None,
                            "right_n_last_valid": loads[0],
                            "left_n_last_valid": loads[1],
                            "last_valid_depth": z[-1],
                        }
                    )
    save(out / "search.csv", searches)
    if rows:
        save(out / "followup.csv", rows)
        # One per distinct crossing. Prefer the common first-batch result.
        distinct = {}
        for r in rows:
            distinct.setdefault((r["seed"], r["level"], r["goal_mm"]), r)
        if len(distinct) >= 3:
            cases = list(distinct.values())[:3]
            replay(
                [Attempt(out / (r["tag"] + ".npz"), r["goal_mm"]) for r in cases],
                out,
                [f"种子 {r['seed']} · {r['level']}%" for r in cases],
                search=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    reproduce(**vars(args))
