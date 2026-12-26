"""Device-side SimmSpline knee chart and Millard shoulder curves."""

import numpy as np
import torch


def cubic(x, y, slope):
    h = np.diff(x)
    d = np.diff(y) / h
    return np.stack(
        [
            y[:-1],
            slope[:-1],
            (3 * d - 2 * slope[:-1] - slope[1:]) / h,
            (slope[:-1] + slope[1:] - 2 * d) / h**2,
        ],
        1,
    )


class Chart:
    def __init__(self, k, device):

        def idx(x):
            return torch.tensor(x, dtype=torch.long, device=device)

        self.keep = idx(k.keep)
        self.base = torch.tensor(np.eye(135)[:, k.keep], device=device)
        self.q, self.i, self.x, self.j = idx([list(t[:4]) for t in k.curves]).T
        self.cols = idx([k.ids[t[3]] for t in k.curves])
        self.compile([row[-1] for row in k.curves], device)

    def compile(self, functions, device):
        def idx(x):
            return torch.tensor(x, dtype=torch.long, device=device)

        import opensim as os

        size = max(f.getSize() for f in functions)
        X = np.full((len(functions), size), np.inf)
        C = np.zeros((len(functions), size - 1, 4))
        for i, f in enumerate(functions):
            x = np.array([f.getX(j) for j in range(f.getSize())])
            u = [os.Vector(1, float(t)) for t in x]
            X[i, : len(x)] = x
            C[i, : len(x) - 1] = cubic(
                x,
                np.array([f.calcValue(t) for t in u]),
                np.array([f.calcDerivative([0], t) for t in u]),
            )
        self.X = torch.tensor(X, device=device)
        self.C = torch.tensor(C, device=device)
        self.row = idx(np.arange(len(functions)))
        self.last = idx(np.isfinite(X).sum(1) - 1)

    def evaluate(self, q):
        return self.lookup(q[:, self.x])

    def lookup(self, x):
        n = (x[:, :, None] > self.X[:, 1:]).sum(2)
        n = torch.minimum(n, self.last - 1)
        t = x - self.X[self.row, n]
        a, b, c, d = self.C[self.row, n].unbind(2)
        value = a + t * (b + t * (c + t * d))
        slope = b + t * (2 * c + t * 3 * d)
        outside = (x < self.X[:, 0]) | (x > self.X[self.row, self.last])
        return value, slope, 2 * c + 6 * t * d, outside.any(1)

    def project(self, q, v):
        _, g, h, bad = self.evaluate(q)
        P = self.base.repeat(len(q), 1, 1)
        P[:, self.i, self.cols] = g
        c = torch.zeros_like(v)
        c[:, self.i] = h * v[:, self.j].square()
        return P, c, bad

    def integrate(self, q, v, h):
        x = q.clone()
        x[:, :3] += h * v[:, :3]
        x[:, 7:] += h * v[:, 6:]
        u = v[:, 3:6] * (0.5 * h)
        angle = torch.linalg.vector_norm(u, dim=1, keepdim=True)
        r = u * torch.sinc(angle / torch.pi)
        w, b = q[:, 3:4], q[:, 4:7]
        x[:, 3:4] = w * angle.cos() - (b * r).sum(1, keepdim=True)
        x[:, 4:7] = angle.cos() * b + w * r + torch.linalg.cross(b, r)
        x[:, 3:7] = torch.nn.functional.normalize(x[:, 3:7])
        y, g, _, outside = self.evaluate(x)
        x[:, self.q] = y
        v[:, self.i] = g * v[:, self.j]
        return x, outside


class Table:
    def __init__(self, curves, low, high, device):
        self.lo = low
        self.step = (high - low) / 4096
        x = np.linspace(low, high, 4097)
        coeff = []
        for f in curves:
            coeff.append(
                cubic(
                    x,
                    np.array([f.calcValue(float(t)) for t in x]),
                    np.array([f.calcDerivative(float(t), 1) for t in x]),
                )
            )
        self.c = torch.tensor(np.array(coeff), device=device)
        self.row = torch.arange(len(curves), device=device)

    def __call__(self, x):
        n = ((x - self.lo) / self.step).long().clamp(0, 4095)
        t = x - self.lo - n.double() * self.step
        a, b, c, d = self.c[self.row, n].unbind(2)
        return a + t * (b + t * (c + t * d)), b + t * (2 * c + t * 3 * d)


class Shoulder:
    def __init__(self, parts, device):
        def put(x):
            return torch.tensor(x, dtype=torch.double, device=device)

        if any(a.getPennationAngleAtOptimalFiberLength() != 0 for a, _ in parts):
            raise ValueError("pennation")
        self.fmax, self.opt, self.slack, self.vm, self.min, self.beta, self.initial = (
            put(
                [
                    [
                        a.getMaxIsometricForce(),
                        a.getOptimalFiberLength(),
                        a.getTendonSlackLength(),
                        a.getMaxContractionVelocity(),
                        a.getMinimumFiberLength(),
                        a.getFiberDamping(),
                        a.getFiberLength(s),
                    ]
                    for a, s in parts
                ]
            ).T
        )
        self.rigid = put([a.getIgnoreTendonCompliance(s) for a, s in parts]).bool()
        self.A = Table([a.getActiveForceLengthCurve() for a, s in parts], 0, 3, device)
        self.P = Table([a.getFiberForceLengthCurve() for a, s in parts], 0, 3, device)
        self.V = Table([a.getForceVelocityCurve() for a, s in parts], -2, 2, device)
        self.T = Table(
            [a.getTendonForceLengthCurve() for a, s in parts], 0.75, 1.25, device
        )

    def advance(self, length, speed, act, fiber, h):
        x = torch.where(self.rigid, (length - self.slack).maximum(self.min), fiber)
        active = act * self.A(x / self.opt)[0]
        passive = self.P(x / self.opt)[0]
        tendon = self.T((length - x) / self.slack)[0]
        v = torch.zeros_like(x)
        for _ in range(7):
            y, d = self.V(v)
            v = v - (active * y + passive + self.beta * v - tendon) / (
                active * d + self.beta
            )
        residual = (active * self.V(v)[0] + passive + self.beta * v - tendon).abs()
        scale = self.vm * self.opt
        v = torch.where(self.rigid, speed / scale, v)
        v = torch.where((x <= self.min) & (v < 0), 0.0, v)
        force = (
            torch.where(
                self.rigid,
                (active * self.V(v)[0] + passive + self.beta * v).relu(),
                tendon,
            )
            * self.fmax
        )
        next_x = torch.where(self.rigid, x, x + h * v * scale)
        bad = ((next_x < self.min) | (~self.rigid & (residual > 1e-9))).any(1)
        return force, next_x, bad


class Tangents:
    def __init__(self, m, ex, device):
        rows = []
        master = []
        slave = []
        for i, j in enumerate(m.eq_obj1id):
            name = m.joint(j).name
            if name not in ex.curves:
                continue
            parent, f = ex.curves[name]
            if m.joint(m.eq_obj2id[i]).name != parent:
                raise ValueError("master")
            rows.append(i)
            slave.append(f)
            if parent in ex.curves:
                master.append((len(rows) - 1, ex.curves[parent][1]))
        self.rows = torch.tensor(rows, device=device)
        self.wrist = torch.tensor([i for i, _ in master], device=device)
        self.f = Chart.__new__(Chart)
        self.f.compile(slave, device)
        self.g = Chart.__new__(Chart)
        self.g.compile([f for _, f in master], device)

    def update(self, x, z, derivative):
        target = x[:, self.rows]
        u = target[:, self.wrist]
        w = u
        for _ in range(5):
            y, g, _, _ = self.g.lookup(w)
            w = w - (y - u) / g
        y, g, _, _ = self.g.lookup(w)
        target[:, self.wrist] = w
        value, slope, _, _ = self.f.lookup(target)
        slope[:, self.wrist] /= g
        z[:, self.rows] = -value
        derivative[:, self.rows] = slope
        return ((y - u).abs() > 1e-8).any(1)
