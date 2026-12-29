"""Distil the measured local branch decisions before advancing each physical body."""

import numpy as np
import torch
from torch import nn
from motionlab.body.anatomy import measurements
from motionlab.models.network import population_features
from motionlab.training.trajectory_batch import Bundle
from .population import inputs, design


class JointFit:
    """Joint action regression on real training states plus verified demonstrations."""

    @torch.no_grad()
    def __init__(self, net, data, coordinates, ridge, order, prior):
        self.net = net
        body = net.body
        _, obs, u = data[0]
        self.ridge = ridge
        self.prior = prior
        self.stats = []
        net.units.copy_(net.units.new_tensor([0.03, 0.009, 0.005, 0.008]))
        net.projection = nn.Parameter(net.projection[:, :0].clone())
        net.phase = nn.Parameter(net.phase[:0].clone())
        net.knots = net.units.new_tensor([-8.0]) if order == 2 else None

        def feature(c):
            z = (torch.as_tensor(c) - net.origin) / net.units
            return population_features(z, net.projection, net.phase, net.knots)

        q = feature(coordinates)
        _, s, vh = torch.linalg.svd(q, full_matrices=False)
        keep = s > s[0] * 1.0e-5
        net.encoder = nn.Parameter(vh[keep].T)
        self.code = q @ net.encoder
        self.demo = feature(np.stack([d[0] for d in data])) @ net.encoder
        self.index = body.indices.numpy()
        self.nom = torch.as_tensor(obs[:, self.index])
        self.h = None
        hidden = []
        last = None
        for row in torch.as_tensor(obs):
            _, last = body.observe(row, memory=last)
            hidden.append(last)
        hidden = torch.stack(hidden)
        self.decisions = len(hidden)
        # Fit against the recurrent memory of the verified origin, no clock at inference.
        self.inv = torch.linalg.pinv(
            torch.cat(
                [
                    torch.ones_like(hidden[:, :1]),
                    torch.cat([torch.zeros_like(hidden[:1]), hidden[:-1]]),
                ],
                -1,
            ),
            rtol=1e-11,
        )
        self.regress = []
        self.controls = torch.as_tensor(u)
        self.train_obs = torch.as_tensor(np.stack([d[1][:, self.index] for d in data]))
        self.train_u = torch.as_tensor(np.stack([d[2] for d in data]))
        self.ref = hidden
        self.response = None
        self.regularize = False
        self.variation = []

    @torch.no_grad()
    def update(self, i, actual, actions, active):
        f = self.code
        b = self.net.body
        mask = torch.from_numpy(active.copy())
        x = torch.as_tensor(actual[:, self.index])
        teacher = torch.as_tensor(actions)
        initial = (x - self.nom[i]) / b.scale
        g = f[mask].T @ f[mask] + self.ridge * torch.eye(f.shape[1], dtype=f.dtype)
        gram = g + self.prior * (self.demo.T @ self.demo)

        def regress(value, prior):
            y = f[mask].T @ value[mask] + self.prior * (self.demo.T @ prior)
            return torch.linalg.solve(gram, y)

        s = regress(initial, (self.train_obs[:, i] - self.nom[i]) / b.scale)
        corrected = (x - b.center) / b.scale - f @ s
        self.h = b.hidden(corrected, self.h)
        u = b.readout(
            corrected, self.ref[i].expand(len(f), -1) if self.regularize else self.h
        )
        if self.regularize:
            self.variation.append(
                (corrected[mask] - (self.nom[i] - b.center) / b.scale).clone()
            )
        delta = regress(teacher - u, self.train_u[:, i] - self.controls[i])
        self.regress.append(torch.cat([s, delta], -1))
        pred = b.readout(corrected, self.h, offset=f @ delta)
        if self.response is not None:
            self.response.centre = (self.nom[i] - b.center) / b.scale
            pred = self.response.adjust(i, corrected, teacher, f @ delta, mask)
        self.stats.append(
            dict(
                i=i,
                n=int(active.sum()),
                max_memory=float((self.h[mask] - self.ref[i]).abs().max()),
                rms=float((pred[mask] - teacher[mask]).square().mean().sqrt()),
            )
        )
        return pred.numpy()

    def finish(self):
        if len(self.regress) != self.decisions:
            raise ValueError("No surviving body across the full action")
        weights = torch.stack(self.regress).transpose(0, 1)
        self.net.readout = nn.Parameter((self.inv @ weights).flatten(0, 1))
        if self.response is not None:
            self.response.finish()
        if self.regularize:
            from .feedback import stabilize

            stabilize(
                self.net,
                (self.nom - self.net.body.center) / self.net.body.scale,
                self.ref,
                self.variation,
            )
        return self.net


def learn(a, net, meta, data, tags, group, log):
    bodies = group(tags[1:]) if a.design == "all" else design(a.design)
    models, states, names = inputs(a.web, bodies, a.cache)
    trained = list(dict.fromkeys(tags + names))
    coords = np.stack([measurements(m, x) for m, x in zip(models, states, strict=True)])
    student = JointFit(net, data, coords, a.ridge, a.order, a.prior)
    if a.mode in ("feedback", "recurrent"):
        student.regularize = a.mode == "recurrent"
        from .feedback import ResponseFit

        student.response = ResponseFit(net.body, student.ref, a.rank, a.feedback_ridge)
    with np.load(a.probes / "responses.npz", allow_pickle=False) as f:
        response = dict(f)
    tutor = Bundle(models[0], response, 4)
    import json

    def emit(i, steps, valid, prefix, y, y0):
        row = dict(**student.stats[-1], steps=steps, remaining=int(valid.sum()))
        print(json.dumps(row), file=log, flush=True)
        if i % 10 == 0 or i == 115:
            print(row, flush=True)

    _, steps, prefix = tutor.learn(
        models, states, a.threads, a.iterations, 0.5, 12.0, emit, student=student
    )
    net = student.finish()
    meta.update(
        condition_count=len(trained),
        rank=net.encoder.shape[1],
        fit_max=None,
        joint_fit=True,
        training_steps=steps,
        physics_cohort=names,
        feedback_fit=student.response is not None,
        refit_memory=student.regularize,
    )
    return net, meta, trained
