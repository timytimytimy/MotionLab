"""Reproduce a rejected shoulder step from the preceding 100 Hz boundary."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from dip_intent import IntentEnv, leg_request, trunk_change
from rib_backward import Discrete, PredictedIntersection


def capture(folder, ms, brake=None, resume=False):
    label = ("brake" if brake else "free") + str(ms)
    path = folder / (label + ".checkpoint")
    env = IntentEnv(
        task="shallow", ms=ms, trunk_delta=trunk_change(brake, 0.12) if brake else None
    )
    base = Discrete.refine
    step = {}

    def refined(s, m, d, P, a):
        try:
            return base(s, m, d, P, a)
        except PredictedIntersection:
            h = m.opt.timestep
            step.update(
                q=d.qpos.copy(),
                v=d.qvel.copy(),
                delta=h * (d.qvel + h * (s.advance @ a)),
                q_candidate=s.probe.d.qpos.copy(),
                J=s.J.copy(),
                start=s.start.copy(),
                gap=s.gaps.copy(),
                F=s.force(a),
                speed=s.speed.copy(),
                margin=s.margin.copy(),
                time=float(d.time),
                request=u,
                applied=env.applied.copy(),
                step=env.env.session.clock.steps + 1,
                h=h,
                refined=int(not np.array_equal(s.start, s.J)),
            )
            raise

    try:
        options = {"checkpoint": json.loads(path.read_text())} if resume else None
        env.reset(seed=7, options=options)
        b = env.env
        snap = None
        with patch.object(Discrete, "refine", refined):
            while b.elapsed < b.horizon:
                if b.elapsed >= (38 if brake else 19):
                    snap = env.checkpoint()
                u = leg_request(b, brake is not None)
                before = env.observe(env.raw)
                obs, reward, done, cut, info = env.step([u])
                if "failure" in info:
                    if (
                        not step
                        or not snap
                        or not done
                        or cut
                        or info["valid_transition"]
                        or info["success"]
                        or reward != -5
                        or info["failure"]["rejected_step"] != step["step"]
                    ):
                        raise ValueError("transition")
                    np.testing.assert_array_equal(obs, before)
                    if not b.done or b.session.run is not None:
                        raise ValueError("session still open")
                    e = info["reason"]
                    if resume:
                        with np.load(folder / (label + ".npz")) as z:
                            for k, v in step.items():
                                np.testing.assert_array_equal(z[k], v, err_msg=k)
                    else:
                        path.write_text(json.dumps(snap, allow_nan=False))
                        np.savez_compressed(folder / (label + ".npz"), **step)
                    print(
                        label,
                        "replay" if resume else "capture",
                        e,
                        step["step"],
                        step["gap"] * 1000,
                        step["F"],
                        step["speed"],
                        flush=True,
                    )
                    if resume:
                        record = {
                            "label": label,
                            "fields_checked": len(step),
                            "boundary_ms": info["observation_at_ms"],
                            "substep": info["substep"],
                            "failure": info["failure"],
                            "valid_transition": info["valid_transition"],
                            "done": done,
                            "cut": cut,
                            "reward": reward,
                        }
                        (folder / (label + ".replay.json")).write_text(
                            json.dumps(record, allow_nan=False) + "\n"
                        )
                    return True
                if done or cut:
                    print(label, info["reason"], b.elapsed, flush=True)
                    if resume:
                        raise ValueError("replay did not reproduce rejection")
                    return False
        raise ValueError("no terminal event")
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--ms", type=float, choices=[0.5, 0.25], default=0.5)
    p.add_argument("--brake", type=Path)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    if a.resume or capture(a.folder, a.ms, a.brake):
        capture(a.folder, a.ms, a.brake, resume=True)
