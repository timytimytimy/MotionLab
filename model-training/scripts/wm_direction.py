"""Directional diagnostic at a single standing start. Fixed subsequent commands."""

import os
import sys
from pathlib import Path

import numpy as np
from native_report import save

GROUPS = {
    "quadriceps": ["vasint", "vaslat", "vasmed", "recfem"],
    "glutes": ["glmax1", "glmax2", "glmax3"],
    "calf": ["soleus"],
    "shoulder": ["probe_SerratusAnterior_M"],
}


def direction(names, group):
    v = np.zeros(436)
    for k in GROUPS[group]:
        for s in "rl":
            v[list(names).index(k + "_" + s)] = 1
    return v / np.linalg.norm(v)


def physical(root, folder, lib, group, ms=1, pulse=0.001):
    from body_session import Session

    with np.load(root / "203.npz", allow_pickle=False) as data:
        u = data["action"][:8]
        names = data["names"]
        start = data["x"][0]
    v = direction(names, group)
    h = min(pulse, 0.25 * min(np.minimum(u[0], 1 - u[0])[v > 0] / v[v > 0]))
    if not h > 0:
        raise ValueError("saturated")
    s = Session(
        folder,
        lib,
        ms,
        8,
        squat=True,
        fiber_start=os.environ.get("ML_FIBER_START", "legacy"),
    )
    for sign in (-1, 1):
        obs = s.reset()
        np.testing.assert_array_equal(s.names, names)
        np.testing.assert_array_equal(np.concatenate(list(obs.values())), start[:707])
        impulse = 0.0
        for i, a in enumerate(u):
            obs, stop, end, info = s.step(a + sign * h * v if i == 0 else a)
            if stop or end != (i == 7):
                raise ValueError("stop")
            rows = info["support"]
            impulse += sum(r["impulse_Ns"] for r in rows)
            yield {
                "group": group,
                "sign": sign,
                "h": format(h, ".17g"),
                "tick": i + 1,
                "z": format(obs["qpos"][2], ".17g"),
                "impulse": format(impulse, ".17g"),
                "contact": int(all(r["min_N"] > 0 for r in rows)),
            }


def compare(root, out):
    import csv

    import torch
    from wm_fit import run

    rows = []

    def callback(model, x, u):
        model.requires_grad_(False)
        u = u[:, :8].clone().requires_grad_()
        y, w = model.rollout(x, u)
        for group in GROUPS:
            with (out / ("direction_" + group + ".csv")).open() as f:
                r = list(csv.DictReader(f))
            v = torch.tensor(direction(model.layer.names, group))
            for tick in (1, 8):
                a, b = sorted(
                    (t for t in r if int(t["tick"]) == tick),
                    key=lambda t: int(t["sign"]),
                )
                if (a["sign"], b["sign"]) != ("-1", "1") or a["h"] != b["h"]:
                    raise ValueError("pair")
                for key, value in [
                    ("z", y[0, tick - 1, 2]),
                    ("impulse", w[0, :tick].sum()),
                ]:
                    fd = (float(b[key]) - float(a[key])) / (2 * float(a["h"]))
                    slope = float(
                        torch.autograd.grad(value, u, retain_graph=True)[0][
                            0, 0
                        ].double()
                        @ v
                    )
                    rows.append(
                        {
                            "group": group,
                            "tick": tick,
                            "channel": key,
                            "physical": fd,
                            "model": slope,
                            "same_sign": int(fd * slope > 0),
                            "bilateral": int(
                                all(
                                    int(t["contact"])
                                    for t in r
                                    if int(t["tick"]) <= tick
                                )
                            ),
                        }
                    )

    list(run(root, True, callback))
    return rows


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:3])
    if len(sys.argv) > 3:
        group = sys.argv[5]
        save(
            out,
            "direction_" + group,
            list(physical(root, Path(sys.argv[3]), sys.argv[4], group)),
        )
    else:
        save(out, "gradients", compare(root, out))
