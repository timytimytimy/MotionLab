"""Neural muscle controllers. No environment, demonstrations or optimizer at inference."""

import mujoco as mj
import torch
from torch import nn


class MotorNet(nn.Module):
    """A two-layer nonlinear policy with a linear skip. No time or tape inputs."""

    def __init__(self, idx, center, scale, projection, phase, head):
        super().__init__()
        for name, y in [
            ("idx", idx),
            ("center", center),
            ("scale", scale),
            ("projection", projection),
            ("phase", phase),
            ("head", head),
        ]:
            if name in ("idx", "center", "scale"):
                self.register_buffer(name, torch.as_tensor(y))
            else:
                self.register_parameter(name, nn.Parameter(torch.as_tensor(y)))

    def forward(self, s):
        z = (s[..., self.idx].to(self.center) - self.center) / self.scale
        h = (z @ self.projection + self.phase).tanh()
        vec = torch.cat((torch.ones_like(z[..., :1]), z, h), dim=-1)
        return (vec @ self.head).clamp(0.0, 1.0)

    @classmethod
    def load(cls, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt["mujoco"] != mj.__version__ or ckpt.get("architecture") != "branch_net":
            raise ValueError("Unexpected policy version")
        net = ResponsiveMotor if "axes" in ckpt["model"] else cls
        return net(**ckpt["model"]), ckpt


class ResponsiveMotor(nn.Module):
    """A state encoder with multiplicative readout for excitation sensitivity.

    The policy has no episode counter, trajectory buffer, stored state sequence
    or phase input. Both the offset and the two linear factors depend on the
    current observation. The learned factors can react before the distribution
    of hidden activations has changed appreciably.
    """

    def __init__(
        self,
        indices,
        center,
        scale,
        encoder,
        bias,
        base,
        axes,
        response,
        projection=None,
        phase=None,
        forecast=None,
    ):
        super().__init__()
        if (projection is None) != (phase is None):
            raise ValueError("Incomplete feature map")
        for key, val in [
            ("indices", indices),
            ("center", center),
            ("scale", scale),
            ("encoder", encoder),
            ("bias", bias),
            ("base", base),
            ("axes", axes),
            ("response", response),
            ("projection", projection),
            ("phase", phase),
            ("forecast", forecast),
        ]:
            if key in ("indices", "center", "scale"):
                self.register_buffer(key, torch.as_tensor(val))
            else:
                self.register_parameter(
                    key, None if val is None else nn.Parameter(torch.as_tensor(val))
                )

    @property
    def lagged(self):
        return self.projection is not None and self.projection.shape[0] == 2 * len(
            self.center
        )

    def observe(self, state, previous=None, memory=None):
        z = (state[..., self.indices].to(self.center) - self.center) / self.scale
        signal = z
        if self.lagged:
            previous_z = (
                z
                if previous is None
                else (previous[..., self.indices].to(self.center) - self.center)
                / self.scale
            )
            signal = torch.cat((z, previous_z), dim=-1)
        return z, self.hidden(signal, memory)

    def forward(self, state, previous=None):
        z, h = self.observe(state, previous)
        return self.readout(z, h)

    def controller(self):
        """Create a stream for one episode, including all its repetitions."""
        previous = None
        memory = None

        def forward(state):
            nonlocal previous, memory
            z, h = self.observe(state, previous, memory)
            if self.lagged:
                previous = state.clone()
            if self.forecast is not None:
                memory = h
            return self.readout(z, h)

        return forward

    def hidden(self, features, memory=None):
        if self.projection is not None:
            features = torch.cos(features @ self.projection + self.phase)
        signal = features @ self.encoder + self.bias
        if memory is not None:
            # Equal-weight evidence from live measurements and next-state prediction.
            signal = (signal + memory @ self.forecast) * 0.5
        return torch.tanh(signal)

    def readout(self, z, h, *, offset=None):
        u = h @ self.base
        if offset is not None:
            u = u + offset
        n = u.shape[-1]
        basis = (h @ self.axes).view(*h.shape[:-1], n, -1)
        drive = (z[..., -n:, None] * basis).sum(-2)
        sensor = torch.cat([z[..., :-n], drive], dim=-1)
        gain = (h @ self.response).view(
            *h.shape[:-1], drive.shape[-1], sensor.shape[-1]
        )
        delta = (gain * sensor[..., None, :]).sum(-1)
        return (u + (basis * delta[..., None, :]).sum(-1)).clamp(0, 1)


def hinge_features(x, knots):
    """ReLU regression features with cross terms for segment/stance interactions."""
    active = ((x[..., :, None] - knots).relu() - (-knots).relu()).flatten(-2)
    cross = (active[..., None] * x[..., None, :]).flatten(-2)
    return torch.cat([x, active, cross], dim=-1)


def population_features(x, projection, phase, knots=None):
    """One common feature map. Exactly zero at the donor."""
    if knots is not None:
        base = hinge_features(x, knots)
        if not phase.numel():
            return base
        # A grid of per-axis hinges can alias several stance/shape combinations.
        # Joint projections supply the missing interactions. Legacy hinge
        # checkpoints have an empty phase and retain the original path.
        return torch.cat(
            (base, 0.05 * (torch.sin(x @ projection + phase) - torch.sin(phase))), -1
        )
    return torch.cat((x, torch.sin(x @ projection + phase) - torch.sin(phase)), -1)


def response_features(x, knots):
    if knots is not None:
        return hinge_features(x, knots)
    return torch.cat([x.relu(), (-x).relu()], dim=-1)


class FamilyMotor(nn.Module):
    def __init__(
        self,
        body,
        origin,
        units,
        projection,
        phase,
        encoder,
        readout,
        expected=None,
        nominal=None,
        response_context=None,
        response_map=None,
        knots=None,
        feedback_knots=None,
    ):
        super().__init__()
        self.body = body
        self.register_buffer("knots", knots)
        self.register_buffer("feedback_knots", feedback_knots)
        for name, val in (("origin", origin), ("units", units)):
            self.register_buffer(name, val)
        for name, val in (
            ("projection", projection),
            ("phase", phase),
            ("encoder", encoder),
            ("readout", readout),
        ):
            self.register_parameter(name, nn.Parameter(val))
        for name, val in (
            ("expected", expected),
            ("nominal", nominal),
            ("response_context", response_context),
            ("response_map", response_map),
        ):
            self.register_parameter(name, None if val is None else nn.Parameter(val))

    def encode(self, condition):
        x = (condition.to(self.origin) - self.origin) / self.units
        latent = (
            population_features(x, self.projection, self.phase, self.knots)
            @ self.encoder
        )
        if self.response_context is not None:
            factors = response_features(x, self.feedback_knots) @ self.response_context
            latent = torch.cat([latent, factors], dim=-1)
        return latent

    def respond(self, h, error, nominal, factors, *, components=False):
        """Decode learned sensory response factors into current muscle excitations."""
        body = self.body
        mixed = (factors[..., None] * h[..., None, :]).flatten(-2)
        extra = mixed @ self.response_map
        a, k = body.axes.shape[1], body.response.shape[1]
        delta_axes, delta_gain = extra.split((a, k), -1)
        n = body.base.shape[1]
        axes = (h @ body.axes + delta_axes).reshape(*h.shape[:-1], n, -1)
        drive = (error[..., -n:, None] * axes).sum(-2)
        sensor = torch.cat([error[..., :-n], drive], -1)
        gain = (h @ body.response + delta_gain).reshape(
            *h.shape[:-1], drive.shape[-1], sensor.shape[-1]
        )
        correction = (gain * sensor[..., None, :]).sum(-1)
        raw = nominal + (axes * correction[..., None, :]).sum(-1)
        if components:
            return h, sensor, raw, axes
        return raw.clamp(0, 1), axes

    def forward(self, state, latent, memory=None, *, feedback=True, details=False, projection=None):
        """One batched neural decision. Memory is cleared only at a new episode."""
        body = self.body
        z = (state[..., body.indices].to(body.center) - body.center) / body.scale
        start = torch.ones_like(z[..., :1])
        last = (
            memory
            if memory is not None
            else start.new_zeros((*z.shape[:-1], body.base.shape[0]))
        )
        prior = torch.cat([start, last], -1)
        rank = self.encoder.shape[1]
        if projection is None:
            cross = (latent[..., :rank, None] * prior[..., None, :]).flatten(-2)
            output = cross @ self.readout
        elif isinstance(projection, torch.Tensor):
            # Differentiable contraction for a tiled group of identical conditions.
            # This tensor belongs to the current forward pass, never a rollout cache.
            groups = len(projection)
            tiled = prior.reshape(-1, groups, prior.shape[-1]).transpose(0, 1)
            output = torch.bmm(tiled, projection).transpose(0, 1).reshape(len(prior), -1)
        else:
            if torch.is_grad_enabled():
                raise ValueError("Static projection is reserved for inference")
            output = projection(prior)
        shift, offset = output.split((z.shape[-1], body.base.shape[-1]), -1)
        observed = z - shift
        h = body.hidden(observed, memory)
        if not feedback:
            if self.nominal is None:
                raise ValueError("Need a fitted nominal readout for the ablation")
            action = (h @ self.nominal + offset).clamp(0, 1)
        elif self.response_map is None:
            action = body.readout(observed, h, offset=offset)
        else:
            err = observed - h @ self.expected
            nominal = h @ self.nominal + offset
            if details == "factors":
                return self.respond(h, err, nominal, latent[..., rank:], components=True)
            action, axes = self.respond(h, err, nominal, latent[..., rank:])
            if details == "response":
                return action, h, err, nominal
        if details:
            if not feedback or self.expected is None or self.nominal is None:
                raise ValueError("A fitted neural feedback policy is required")
            if self.response_map is None:
                axes = (h @ body.axes).reshape(*h.shape[:-1], action.shape[-1], -1)
            nominal = h @ self.nominal + offset
            component = ((action - nominal)[..., None] * axes).sum(-2)
            error = observed - h @ self.expected
            return action, h, axes, component, error
        return action, h

    @torch.no_grad()
    def controller(self, condition, *, feedback=True):
        latent = self.encode(torch.as_tensor(condition))
        previous = None

        def advance(x):
            nonlocal previous
            u, previous = self(x, latent, previous, feedback=feedback)
            return u

        return advance

    @classmethod
    def load(cls, path, device="cpu"):
        record = torch.load(path, map_location=device, weights_only=True)
        if (
            record["architecture"] != "conditional-muscle-v1"
            or record["mujoco"] != mj.__version__
        ):
            raise ValueError("Incompatible policy or physics version")
        return cls.from_state(record.pop("state")), record

    @classmethod
    def from_state(cls, weights):
        body = ResponsiveMotor(
            **{k[5:]: v for k, v in weights.items() if k.startswith("body.")}
        )
        net = cls(
            body, **{k: v for k, v in weights.items() if not k.startswith("body.")}
        )
        return net


def initial_shift(motor, code):
    """The trained sensory offset when recurrent memory is zero.

    readout operates on the tensor product of subject code and (1, memory).
    Only the leading coefficient of each block contributes at reset.
    """
    h, n = motor.expected.shape
    return code[..., : motor.encoder.shape[1]] @ motor.readout[:: h + 1, :n]


@torch.no_grad()
def fit_origin(motor, initial, condition):
    """Single observation mean fitted on the original training starts only."""
    if (
        initial.ndim != 2
        or condition.ndim != 2
        or not len(initial)
        or len(initial) != len(condition)
    ):
        raise ValueError("Expected matching training states and measurements")
    b = motor.body
    observed = initial[:, b.indices].to(b.center)
    offset = initial_shift(motor, motor.encode(condition))
    return (observed - offset * b.scale).mean(0)


class MusclePolicy(nn.Module):
    """Use the student's actual nominal and feedback matrices in the PPO graph."""

    def __init__(self, motor, relative=False, *, sensor_origin=None):
        super().__init__()
        if motor.response_map is None or motor.body.forecast is None:
            raise ValueError("Expected a fitted recurrent muscle policy")
        self.motor = motor.float()
        self.relative = relative
        if sensor_origin is not None:
            if (
                relative
                or sensor_origin.shape != motor.body.center.shape
                or not torch.isfinite(sensor_origin).all()
            ):
                raise ValueError("Invalid or ambiguous reset normalization")
            sensor_origin = sensor_origin.detach().clone().to(motor.body.center)
        self.register_buffer("sensor_origin", sensor_origin)
        indices = motor.body.indices
        if relative and (len(indices) < 3 or int(indices[2]) != 2):
            raise ValueError("Missing vertical root coordinate")
        # Unused in the conditional branch. The active base is motor.nominal.
        self.motor.body.base.requires_grad_(False)
        for p in self.parameters():
            if not p.numel():
                p.requires_grad_(False)

    def context(self, condition, initial):
        code = self.motor.encode(condition)
        if self.sensor_origin is not None:
            # Estimate the subject offset before applying the nonlinear
            # sensory encoder. A corrupted first hidden state cannot bias
            # the normalization. No excitation or target posture is stored.
            b = self.motor.body
            origin = self.sensor_origin + initial_shift(self.motor, code) * b.scale
            return code, initial[..., b.indices] - origin
        if not self.relative:
            return code, None
        # Express vertical motion relative to the observed starting height.
        # A fixed offset to the observation never enters the simulator state.
        _, _, error, _ = self.motor(initial, code, details="response")
        offset = error[..., 2] * self.motor.body.scale[2]
        return code, offset

    def forward(self, state, context, memory=None):
        code, offset = context
        if offset is not None:
            state = state.clone()
            if self.sensor_origin is not None:
                ix = self.motor.body.indices
                state[..., ix] = state[..., ix] - offset
            else:
                state[..., 2] = state[..., 2] - offset
        return self.motor(state, code, memory)

    def controller(self, condition, *, feedback=True):
        if not feedback:
            raise ValueError("Only the complete feedback policy is supported")
        context = memory = None

        @torch.no_grad()
        def advance(state):
            nonlocal context, memory
            if context is None:
                context = self.context(torch.as_tensor(condition), state)
            action, memory = self(state, context, memory)
            return action

        return advance

    def record(self, meta):
        return {
            "architecture": "muscle-ppo-v1",
            "state": self.motor.state_dict(),
            "relative": self.relative,
            "sensor_origin": self.sensor_origin,
            "meta": meta,
        }

    @classmethod
    def from_record(cls, record):
        if (
            record["architecture"] != "muscle-ppo-v1"
            or record["meta"]["mujoco"] != mj.__version__
        ):
            raise ValueError("Incompatible policy or physics version")
        return cls(
            FamilyMotor.from_state(record["state"]),
            record["relative"],
            sensor_origin=record.get("sensor_origin"),
        ), record["meta"]
