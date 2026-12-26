"""Build private supervision from a checked muscle rollout and reconstructed motion."""

import argparse

import numpy as np
import torch
from dip_dynamics import direct
from squat_transfer import human, open_body, read


@torch.no_grad()
def collect(data, archive, out):
    torch.set_num_threads(1)
    env, br, _pi = open_body()
    live = env.session.live
    live.knee.native_newton = True
    live.knee.acceleration_solver = direct
    live.drive.base.vectorized = True
    raw = np.load(archive)
    obs = raw["obs"]
    if str(raw["reason"]) != "recovered" or obs.shape[1] != 1154:
        raise ValueError("expected recovered 438 rollout")
    np.testing.assert_allclose(obs[0, 709:1147], env.bias, atol=1e-7)
    samples = []
    for u in obs[1:, 709:1147]:
        x, h, s = read(env, br)
        samples.append((x, h, s))
        _, _, end, cut, info = env.step(u - env.bias)
        if end or cut:
            break
    print(len(samples), info["reason"], flush=True)
    if not info["success"]:
        raise ValueError("archive replay failed")
    x, h, s = [torch.cat(items) for items in zip(*samples, strict=True)]
    data = np.load(data)
    goals, state = human(data, br)
    # Rebuild old kinematics for offline supervision only. Recruitment estimates
    # are activation proxies. Ground plates do not give independent toe loads.
    ids = [list(data["muscles"]).index(name) for name in br.actor.parts[0]]
    act = torch.Tensor(data["activation"][:, ids])
    touch = torch.zeros(len(act), 4)
    touch[:, ::2] = torch.Tensor(data["wrench"][:, :, 2]).abs()
    hx = br.feedback.read(state + (act, touch), torch.cat([act[:1], act[:-1]]))
    drop = torch.Tensor(data["com"][0, 2] - data["com"][:, 2])
    torch.save(
        {
            "names": tuple(env.session.names),
            "x": x,
            "h": h,
            "s": s,
            "u": torch.Tensor(obs[1 : len(samples) + 1, 709:1147]),
            "bottom": torch.Tensor(obs[: len(samples), -4]),
            "hx": hx,
            "goals": goals,
            "drop": drop,
        },
        out,
    )
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "archive", "out"):
        p.add_argument(k)
    collect(**vars(p.parse_args()))
