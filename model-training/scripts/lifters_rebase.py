"""Re-encode verified BC states with FP64 wrap geometry, keeping all targets."""

import argparse
from pathlib import Path

import numpy as np
import torch
from live_feedback import PreciseMuscles, fixture
from web_ppo import EndToEnd, load
from web_widths import corpus


@torch.no_grad()
def precise_rows(x, *, geometry=None):
    if geometry is None:
        model = fixture(False).compile()
        geo = PreciseMuscles(model)
    else:
        model, geo = geometry
    ids = torch.tensor(geo.geo.kin.info.indep_ids) - 1
    n = model.njnt - 1
    offset = 11 + 2 * n
    width = model.nu
    length, velocity = geo.length_velocity(x[:, 5 + ids], x[:, 11 + n + ids])
    force = geo.force(length, velocity, x[:, offset + 4 * width : offset + 5 * width])
    x[:, offset : offset + 3 * width] = torch.cat([length, velocity, force], 1).float()
    return x


def direct_input(rows, context, *, geometry=None):
    """One wrap64 observation contract for cloning and native policy inference."""
    if rows.ndim != 2 or rows.shape[1] < 2686 or context.shape != (len(rows), 6):
        raise ValueError("expected projected observations and six context values")
    projected = precise_rows(rows[:, :2686].double().clone(), geometry=geometry)
    return torch.cat([projected, context.to(projected)], 1)


@torch.no_grad()
def rebase(source, demos, dest):
    torch.set_num_threads(1)
    ck = load(source)
    rows, targets, tasks, names = corpus(demos, conditioned=True)
    np.testing.assert_array_equal(names, ck["names"])
    if list(tasks.items()) != list(ck["tasks"].items()):
        raise ValueError("demonstration order")
    state = ck["state"]
    old = state["centers"]
    p = EndToEnd(state, 0.001)
    x = rows[:, :2686].double()
    ctx = torch.zeros(len(x), 6, dtype=x.dtype)
    ctx[:, -1] = old[:, -1]

    def embed():
        return torch.cat(
            [
                p.teacher.pi.obs_norm(x[:, :2141]),
                p.teacher(torch.cat([x, ctx], 1)).tanh(),
                ctx[:, -1:],
            ],
            1,
        )

    before = embed()
    torch.testing.assert_close(
        p(torch.cat([x, ctx], 1))[0].mean, targets, atol=1e-10, rtol=0
    )
    precise_rows(x)
    state["centers"] = embed()
    ck["observation"] = "wrap64"
    torch.testing.assert_close(
        EndToEnd(state, 0.001)(torch.cat([x, ctx], 1))[0].mean,
        targets,
        atol=1e-10,
        rtol=0,
    )
    print(
        "states",
        len(x),
        "feature change",
        (before - state["centers"]).abs().max().item(),
    )
    with dest.open("xb") as f:
        torch.save(ck, f)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("source", type=Path)
    arg.add_argument("dest", type=Path)
    arg.add_argument("demos", nargs="+", type=Path)
    a = arg.parse_args()
    rebase(a.source, a.demos, a.dest)
