"""Distill physical feedback at multiple operating points into one conditional actor.

We only use the new anchor actors to read back their identified response on a
verified teacher trace. Inference has one recurrent encoder. Feedback directions
and gains are decoded jointly for each technique from this same hidden code.
"""

import hashlib

import numpy as np
import torch

from motionlab.body.anatomy import key
from motionlab.body.subjects import Shape
from motionlab.data.artifacts import sha
from motionlab.models import MotorNet


@torch.no_grad()
def condition_response(net, meta, samples, hidden, paths):
    targets = {name: i for i, name in enumerate(meta["sources"][1:])}
    if len(paths) != len(targets):
        raise ValueError("One physical response per secondary technique required")
    slots = [None] * len(paths)
    info = [None] * len(paths)
    nominal = net.body
    inv = torch.linalg.pinv(hidden, rtol=1.0e-10)
    for path in paths:
        trained, rec = MotorNet.load(path)
        inputs = rec["inputs"]
        source = inputs["data"]
        if source not in targets:
            raise ValueError("Response not from a verified training technique")
        i = targets.pop(source)
        cond = rec["condition"]
        anchor = key(cond["width"], Shape(*cond["shape"]))
        if (
            any(rec[k] != meta[k] for k in ("goal", "period", "block", "mujoco"))
            or cond["pitch"] != meta["condition"]["pitch"]
            or inputs["measurements"] != meta["inputs"]["measurements"]
            or inputs["physics"] != meta["inputs"]["physics"]
            or not torch.equal(nominal.indices, trained.indices)
            or not torch.equal(nominal.scale, trained.scale)
        ):
            raise ValueError("Unmatched response conditions or sensors")
        j = meta["conditions"].index(anchor)
        register = {r["case"]: r["sha"] for r in meta["examples"]}
        for batch in inputs.get("visits", []):
            if "conditions" in batch and (
                batch["conditions"][0] != anchor
                or any(
                    register.get(tag) != sig
                    for tag, sig in zip(
                        batch["conditions"][1:], batch["examples"], strict=True
                    )
                )
            ):
                raise ValueError("Response contains cases outside this training batch")
        c, seq, u = samples[j]
        full = np.repeat(u, rec["block"], axis=0)[: rec["period"]]
        if (
            hashlib.sha256(full.tobytes()).hexdigest() != rec["actions"]
            or hashlib.sha256(seq[0].tobytes()).hexdigest() != inputs["reset"]
        ):
            raise ValueError("Archived training demonstration and response disagree")
        state = None
        codes = []
        pred = []
        for sample in torch.as_tensor(seq):
            z, state = trained.observe(sample, memory=state)
            codes.append(state)
            pred.append(trained.readout(z, state))
        if not torch.allclose(
            torch.stack(pred), torch.as_tensor(u), rtol=0, atol=1.0e-5
        ):
            raise ValueError("Teacher on its own nominal states is not reproduced")
        h = torch.stack(codes)
        delta = torch.cat(
            (
                h @ trained.axes - hidden @ nominal.axes,
                h @ trained.response - hidden @ nominal.response,
            ),
            dim=1,
        )
        mapped = inv @ delta
        if not torch.allclose(hidden @ mapped, delta, rtol=1.0e-8, atol=1.0e-8):
            raise ValueError("Shared memory is insufficient for response factors")
        slots[i] = mapped
        info[i] = dict(
            source=source,
            anchor=anchor,
            weights=sha(path),
            bank=inputs["bank"],
            visits=inputs.get("visits", []),
        )
    net.response_map = torch.nn.Parameter(torch.cat(slots))
    meta["response_anchors"] = info
