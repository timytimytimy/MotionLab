"""Fresh, matched starts for imitation and feedback. No saved actor is loaded."""

import hashlib
import numpy as np
import torch

from motionlab.data.feedback import train_response, features
from motionlab.training.conditioning import FreshMotor, fit, recurrent_update


@torch.no_grad()
def clone_family(
    model,
    samples,
    axes,
    period,
    block,
    goal,
    units,
    variation,
    *,
    device,
    seed,
    scale=9.0,
    width=192,
):
    """Fit the measured-state encoder and excitation readout with zero feedback.

    The basis specifies the available actuator coordinates. No offline recovery
    action, future test state, policy or reference is supplied at inference.
    """
    _, obs, action = samples[0]
    if (
        obs.shape != (len(action), model.nq + model.nv + model.na)
        or axes.shape[:2] != action.shape
    ):
        raise ValueError("Invalid supervised state or muscle dimensions")
    if not np.isfinite(axes).all():
        raise ValueError("Invalid basis")
    raw = np.zeros((len(obs), 1, obs.shape[-1]))
    data = dict(obs=obs, action=action, Z=axes, raw=raw)
    d = axes.shape[-1]
    empty = np.zeros((len(obs), d, len(features(model)[0]) + d))
    body = train_response(
        model,
        data,
        empty,
        width,
        seed,
        correct=False,
        encoded=True,
        predictive=True,
        residual_forecast=True,
        robust_forecast=True,
        logit_scale=scale,
    )
    meta = dict(
        initial=hashlib.sha256(obs[0].tobytes()).hexdigest(),
        period=period,
        block=block,
        goal=goal,
    )
    net, cfg = fit(
        FreshMotor(body, meta),
        samples,
        device=device,
        seed=seed,
        dim=0,
        lengthscales=units,
    )
    # Refit only the input code to the spread seen in the same supervised batch.
    states = torch.as_tensor(obs, device=device, dtype=net.encoder.dtype)
    z = (states[:, body.indices] - body.center) / body.scale
    hidden = None
    codes = []
    for row in z:
        hidden = body.hidden(row, hidden)
        codes.append(hidden)
    codes = torch.stack(codes)
    variation = torch.as_tensor(variation, device=device, dtype=z.dtype)
    recurrent_update(body, codes, z, [variation, -variation], logit_scale=scale)
    cfg.update(
        initial=meta["initial"],
        forecast_logits=scale,
        observation_regularization="cross_subject",
    )
    return net, cfg, codes


@torch.no_grad()
def assign_response(net, codes, bases, gains):
    """Fit a shared recurrent readout and per-context low-dimensional deviations."""
    body = net.body
    device = body.encoder.device
    if not len(bases) or len(bases) != len(gains):
        raise ValueError("Expected a response per training context")
    inverse = torch.linalg.pinv(codes, rtol=1.0e-10)

    def project(values):
        raw = torch.as_tensor(
            np.stack(values), device=device, dtype=codes.dtype
        ).flatten(2)
        if raw.shape[1] != len(codes) or not torch.isfinite(raw).all():
            raise ValueError("Invalid muscle responses")
        return inverse @ raw

    axes = project(bases)
    response = project(gains)
    if axes.shape[1:] != body.axes.shape or response.shape[1:] != body.response.shape:
        raise ValueError("Feedback dimensions changed")
    body.axes.copy_(axes[0])
    body.response.copy_(response[0])
    if len(axes) > 1:
        matrix = torch.cat([axes[1:] - axes[:1], response[1:] - response[:1]], dim=-1)
        net.response_map = torch.nn.Parameter(matrix.flatten(0, 1))
