"""A stochastic skill choice per squat, decoded from the *live* state at 100 Hz.

The extra policy learns to modulate the feedback gains for a commanded depth.
There is no reference lookup, time input or offline action label.
"""

import numpy as np
import torch

from motionlab.body.physics import arms, basis, gains, mj
from motionlab.experiments.studies._shared.bilateral import validate
from motionlab.experiments.studies._shared.skill_model import SkillPolicy


def features(m, actor, initial, run, width, *, arms_included=False):
    """Whiten leading state variations measured in an autonomous nominal rollout."""
    validate(m, actor.body.q)
    x = run["states"][:-1]
    scales = actor.body.scale[:177].numpy()
    a = (x[:, :177] - initial[:177]) / scales
    _, s, v = np.linalg.svd(a, full_matrices=False)
    embed = (v[:width] / s[:width, None] * len(x) ** 0.5).T / scales[:, None]
    d = mj.MjData(m)
    jac = []
    for state in x[::10]:
        d.qpos[:] = state[: m.nq]
        mj.mj_forward(m, d)
        jac.append(arms(m, d, basis(m, d))[:, 6:] * gains(m, d)[:, None])
    mat = np.mean(jac, 0)
    shared = mat[274:314, 17:24] + mat[314:, 24:31]
    synergy = np.zeros((354, 8))
    synergy[274:314, :7] = synergy[314:, :7] = shared
    synergy[:, 7] = mat[:, 0]
    if arms_included:
        synergy = np.column_stack(
            (synergy, mat[:, 4] + mat[:, 11], mat[:, 6] + mat[:, 13])
        )
    sy = np.linalg.qr(synergy)[0]
    return [torch.as_tensor(t, dtype=torch.float32) for t in (initial[:177], embed, sy)]


def assemble():
    import argparse
    import hashlib
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Assemble one conditional actor. Always revalidate the result."
    )
    parser.add_argument("weight", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--spacing", type=int, nargs=2, metavar=("GOAL", "HALF"))
    parser.add_argument("--extension", type=Path)
    parser.add_argument("--frontier", type=int)
    args = parser.parse_args()
    if not args.extension and not args.spacing and args.frontier is None:
        parser.error("Choose a spacing, an extension or a frontier")
    torch.set_num_threads(1)
    net = SkillPolicy.load(args.weight)
    sources = [args.weight]
    if args.spacing:
        net = net.respace(*args.spacing)
    if args.extension:
        net = net.extend_from(SkillPolicy.load(args.extension))
        sources.append(args.extension)
    if args.frontier is not None:
        net = net.frontier(args.frontier)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(net.checkpoint(), args.out / "policy.pt")
    (args.out / "config.json").write_text(
        json.dumps(
            {
                "initial_sha256": [
                    hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
                ],
                "spacing": args.spacing,
                "frontier": args.frontier,
                "mujoco": mj.__version__,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    assemble()
