"""Validate only the rows shared by name with the physical 354-channel teacher."""

import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from body_cpu import fixture
from trc_rig import FRAMES, Rig, family
from trc_session import Probe
from w0_imagine import probe


def indices(old, new):
    if (
        len(set(old)) != 354
        or len(old) != 354
        or len(new) != 428
        or len(set(new)) != 428
    ):
        raise ValueError("order")
    shared = [(old.index(k), i) for i, k in enumerate(new[:358]) if k in old]
    missing = [n for n in old if n not in new[:358]]
    if len(shared) != 296 or any(
        family(n) not in ("IL_R", "LTpT_R", "LTpT_T") for n in missing
    ):
        raise ValueError(("unexpected removal", len(shared), len(missing)))
    return shared


@torch.no_grad()
def test(r, path, weights, files):
    session = Probe(r, path)
    session.reset(FRAMES[0], 1)
    names = session.names
    session.close()
    old = fixture(False).compile()
    shared = indices([old.actuator(i).name for i in range(old.nu)], names)
    src, dst = map(list, zip(*shared, strict=True))
    untouched = sorted(set(range(428)) - set(dst))
    if len(files) != 5 or len(set(files)) != 5:
        raise ValueError("development files")
    errors = []
    wrong = []
    expanded = None

    def capture(pi, obs, goal, expected):
        nonlocal expanded
        if expanded is None:
            expanded = copy.deepcopy(pi)
            head = pi.dec[-1]
            layer = torch.nn.Linear(head.in_features, 428)
            layer.weight.zero_()
            layer.bias.zero_()
            layer.weight[dst] = head.weight[src]
            layer.bias[dst] = head.bias[src]
            expanded.dec[-1] = layer
        got = expanded(obs, goal)
        if not torch.isfinite(got).all() or not torch.all(got[:, untouched] == 0.5):
            raise ValueError("mask")
        errors.append((got[:, dst] - expected[:, src]).abs().max().item())
        wrong.append((got[:, :296] - expected[:, src]).abs().max().item())

    list(probe(weights, files, True, inspect_action=capture))
    if len(errors) != 100 or max(errors) > 1e-5 or max(wrong) <= 1e-5:
        raise ValueError("transfer")
    return {
        "version": "w0-cpu-only",
        "target_order": hashlib.sha256("\n".join(names).encode()).hexdigest(),
        "shared": len(shared),
        "removed": 354 - len(shared),
        "unassigned": len(untouched),
        "clips": len(files),
        "steps_per_clip": len(errors),
        "max_error": max(errors),
        "wrong_positional_error": max(wrong),
        "new_body_actuated": False,
        "training_authorized": False,
    }


if __name__ == "__main__":
    folder, lib, source, path, dest = map(Path, sys.argv[1:])
    result = test(
        Rig(folder, lib, source, thumb=True),
        path,
        os.environ["W0_WEIGHTS"],
        os.environ["KIT_DEV_FILES"].split(":"),
    )
    (dest / "transfer.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
