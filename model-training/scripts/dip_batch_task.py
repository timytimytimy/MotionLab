"""Batched dip support window and policy coordinates. No direct joint actuators."""

import torch
from dip_rigid import mv


class Support:
    width = 5

    def __init__(self, b, env):
        m = env.body.m

        def ids(x):
            return torch.tensor(x, device=b.device, dtype=torch.long)

        def pair(name):
            return [name + "_" + s for s in "rl"]

        self.heels = ids([m.body(k).id for k in pair("calcn")])
        self.feet = ids([m.body(k).id for k in pair("calcn") + pair("toes")])
        self.torso = m.body("torso").id
        self.head = m.body("head").id
        self.hip = ids([m.joint(k).qposadr[0] for k in pair("hip_flexion")])
        self.knee = ids([m.joint(k).qposadr[0] for k in pair("knee_angle")])
        ankle = [m.joint(k).id for k in pair("ankle_angle")]
        self.ankle = ids(m.jnt_bodyid[ankle])
        self.anchor = b.put(m.jnt_pos[ankle])
        self.origin = b.geo(b.q[:1], True)[:, self.heels, 0, :2]
        self.side = b.put(
            [
                [
                    m.body(m.geom_bodyid[i]).name.endswith("_" + side)
                    for i in b.constraints.support.tolist()
                    for _ in range(2)
                ]
                for side in "rl"
            ]
        )
        clock = env.body.session.clock
        self.lumbar = ids([m.joint(k).qposadr[0] for k in clock.f])
        self.scale = b.put(list(clock.f.values()))
        self.bounds = b.put([clock.bounds[k] for k in clock.f])

    def measure(self, b, p, axis, points, jar, D):
        cone = jar[:, 45:].reshape(b.n, 16, 3)
        z = cone[:, :, 0]
        norm = torch.linalg.vector_norm(cone[:, :, 1:], dim=2)
        load = torch.maximum(-z, (norm - z) * 0.5).relu() * D[:, 45::3]
        ankles = p[:, self.ankle]
        anchor = ankles[:, :, 0] + mv(ankles[:, :, 1:].mT, self.anchor)
        heels = p[:, self.heels]
        rear = ((points[:, None] - anchor[:, :, None]) * heels[:, :, None, 1]).sum(
            3
        ) < 0
        ok = ((self.side * rear * load[:, None]).sum(2) > 0).all(1)
        slip = torch.linalg.vector_norm(heels[:, :, 0, :2] - self.origin, dim=2).amax(1)
        speed = torch.linalg.vector_norm(
            mv(axis[:, :, 0].mT, b.v * b.rig.anc[self.torso]), dim=1
        )
        hip = b.q[:, self.hip].abs().amax(1)
        knee = b.q[:, self.knee].abs().amax(1)
        return torch.stack([(~ok).double(), slip, speed, hip, knee], 1)

    def invalid(self, q):
        x = q[:, self.lumbar] / self.scale
        return ((x < self.bounds[:, 0]) | (x > self.bounds[:, 1])).any(1)

    def features(self, b):
        p, axis, _, _ = b.geo(b.q)
        x = p[:, :, 0] + mv(p[:, :, 1:].mT, b.rig.ip)
        w, u = axis.unbind(2)
        vel = b.rig.anc @ (u * b.v[:, :, None]) + torch.linalg.cross(
            b.rig.anc @ (w * b.v[:, :, None]), x
        )
        mass = b.rig.mass / b.rig.mass.sum()
        return mass @ x, mass @ vel, p[:, self.feet, 0].mean(1), p[:, self.head, 0, 2]


class VectorDip:
    """Synchronous development rollouts, masked through the end of a batch."""

    def __init__(self, b, env, graph=True):
        if (
            env.layout != "original"
            or env.body.action_map != "linear"
            or abs(b.h - 0.0005) > 1e-12
        ):
            raise ValueError(
                "requires original observations and linear excitation at 0.5 ms"
            )
        self.b = b
        self.horizon = env.body.horizon
        self.goal = env.body.goal
        self.z0 = env.body.z0
        self.mode = env.reward_mode
        self.bias = b.put(env.body.bias)
        self.A = b.put(env.h.A)
        self.eye = torch.eye(len(self.A), device=b.device, dtype=torch.double) * 0.01
        self.basis = b.put(env.prior["basis"])
        self.q0 = b.put(env.prior["q0"])
        self.span = b.put(env.h.span)
        self.pos = torch.tensor(env.h.position, device=b.device, dtype=torch.long)
        self.vel = torch.tensor(env.h.speed, device=b.device, dtype=torch.long)
        self.graph = graph
        self.bounds = b.put([1.0, 1e-6, 1e-6, 1e-12, 1e-9, 1e-6])
        b.event_bounds = self.bounds
        if graph:
            b.capture(self.bias.repeat(b.n, 1))

    def reset(self):
        b = self.b
        b.reset()
        self.time = 0
        self.last = self.bias.repeat(b.n, 1)
        self.filtered = b.q.new_zeros(b.n, len(self.basis))
        self.lock = b.q.new_zeros(b.n)
        self.value = self.lock.clone()
        self.bottom = self.lock.bool()
        self.done = self.bottom.clone()
        self.invalid = self.bottom.clone()
        self.mult = b.q.new_zeros(b.n, len(self.A))
        self.peak = self.lock.clone()
        self.qp_error = self.lock.clone()
        obs = self.observe()
        self.risk = self.drift()
        return obs

    def observe(self):
        com, vel, feet, head = self.b.support.features(self.b)
        self.drop = self.z0 - com[:, 2]
        self.dx = com[:, 0] - feet[:, 0]
        self.vx = vel[:, 0]
        self.distance = torch.linalg.vector_norm(com[:, :2] - feet[:, :2], dim=1)
        self.fall = (head < 0.55) | (com[:, 2] < 0.45) | (self.distance > 0.4)
        x = torch.stack(
            [
                ~self.bottom,
                self.bottom,
                self.drop / self.goal,
                vel[:, 2],
                self.dx / 0.1,
                self.vx,
                self.lock / 50,
            ],
            1,
        )
        return torch.cat([x, self.filtered], 1).float()

    def drift(self):
        x = ((self.dx + 0.25 * self.vx) / 0.06).square()
        return x / (1 + x)

    def command(self, action):
        b = self.b
        self.filtered += (action[:, :-2] - self.filtered) / 20
        y = (
            action[:, -2:-1] * 2 * (b.q[:, self.pos] - self.q0)
            + action[:, -1:] * 0.1 * b.v[:, self.vel]
        ) / self.span + self.filtered @ self.basis
        # Dual Newton for the exact box-constrained recruitment objective.
        x = self.mult
        scales = 0.5 ** torch.arange(12, device=x.device, dtype=x.dtype)
        for iteration in range(12):
            raw = x @ self.A + self.bias
            free = ((raw > 0) & (raw < 1)).double()
            g = 0.01 * x + (raw.clamp(0, 1) - self.bias) @ self.A.T - y
            # End only when every world already satisfies stationarity
            # well inside the independent final recruitment check.
            if iteration >= 2 and (g.abs().amax() < 1e-13).item():
                break
            H = (self.A * free[:, None]) @ self.A.T + self.eye
            step, status = b.solve(H, g)
            # Backtrack across changes of active set using the exact change
            # of the convex dual objective, with no regularization changes.
            shift = -scales[:, None, None] * (step @ self.A)[None]
            bounded = raw.clamp(0, 1)
            du = (raw + shift).clamp(0, 1) - bounded
            slope = (step * g).sum(1)
            change = (du * (raw - bounded + shift - 0.5 * du)).sum(2)
            change += 0.005 * scales[:, None].square() * step.square().sum(1)
            ok = change <= 0.999 * scales[:, None] * slope
            alpha = torch.where(ok, scales[:, None], 0.0).amax(0)
            x = x - alpha[:, None] * step
            self.invalid |= status != 0
        self.mult = x
        u = (x @ self.A + self.bias).clamp(0, 1)
        residual = (0.01 * x + (u - self.bias) @ self.A.T - y).abs().amax(1)
        self.qp_error = self.qp_error.maximum(residual)
        self.invalid |= ~(residual < 1e-8)
        return u.contiguous()

    def step(self, action, load=None):
        b = self.b
        if load is None:
            b.push.zero_()
        else:
            b.push.copy_(load)
        b.window.zero_()
        previous_filter = self.filtered.clone()
        u = self.command(action.double().clamp(-1, 1))
        command_ok = ~self.invalid
        for _ in range(20):
            if self.graph:
                b.replay(u)
            else:
                b.tick(u, 4, 12)
        self.range_terminal = command_ok & b.range_first
        self.invalid |= b.range_first
        self.time += 1
        self.invalid |= ~(b.errors < self.bounds).all(1)
        # A failed partial window cannot earn a lock frame or set a new peak.
        limits = b.constraints
        self.invalid |= (
            limits.limited
            & ((b.q[:, 7:] < limits.range[:, 0]) | (b.q[:, 7:] > limits.range[:, 1]))
        ).any(1)
        self.filtered = torch.where(
            self.invalid[:, None], previous_filter, self.filtered
        )
        missing, slip, speed, hip, knee = b.window.T
        supported = (~self.invalid) & (missing == 0) & (slip < 0.03)
        obs = self.observe()
        self.peak = torch.where(self.invalid, self.peak, self.peak.maximum(self.drop))
        self.bottom |= (
            supported
            & (self.drop >= self.goal)
            & (b.q[:, b.support.knee] > 0.35).all(1)
        )
        stable = (
            supported
            & (self.drop.abs() < 0.025)
            & (speed < 0.5)
            & (self.distance < 0.10)
            & (knee < 0.30)
            & (hip < 0.35)
        )
        self.lock = torch.where(
            self.invalid,
            self.lock,
            torch.where(stable & self.bottom, self.lock + 1, 0.0),
        )
        success = (self.lock >= 50) & (~self.fall) & (~self.invalid)
        value = torch.where(
            self.bottom,
            2 + (1 - self.drop.abs() / self.goal).relu(),
            (self.drop / self.goal).clamp(0, 1),
        )
        if self.mode == "A":
            value += self.lock / 50
        reward = (
            value
            - self.value
            + 3 * success
            - 3 * self.fall
            - 0.1 * b.act.square().mean(1)
            - 0.1 * (u - self.last).square().mean(1)
        )
        if self.mode != "A":
            balance = (
                0.25 * (-(self.distance / 0.1).square()).exp()
                + 0.2 * supported
                + 0.15 / (1 + speed.square())
                - 0.6
            )
            reward += 0.02 * (self.lock > 0) + 0.08 * balance
            risk = self.drift()
            if self.mode == "C":
                reward += 0.5 * (self.risk - risk) - 0.04 * risk
            self.risk = risk
        self.value = value
        self.last = u
        obs[:, 0] = ~self.bottom
        obs[:, 1] = self.bottom
        obs[:, 6] = self.lock / 50
        end = self.invalid | success | self.fall
        cut = (~end) & (self.time >= self.horizon)
        self.done |= end | cut
        return obs, torch.where(self.invalid, -5.0, reward), end, cut, success
