"""FP64 high-flexion terms shared by the CPU tensor and CUDA backends."""

import numpy as np
import torch
from dip_rigid import mv


class Excursions:
    def __init__(self, body, device):
        routes = body.routes.knee.routes
        self.rows = torch.tensor(
            [[list(body.ids).index(i) for i in ids] for ids, *_ in routes],
            device=device,
        )
        self.q = torch.tensor([int(row[1]) for row in routes], device=device)
        self.v = torch.tensor([int(row[2]) for row in routes], device=device)
        self.grid = torch.tensor(routes[0][-1].x, device=device)
        for *_, f in routes:
            np.testing.assert_array_equal(f.x, routes[0][-1].x)
        self.coeff = torch.tensor(
            np.stack([r[-1].c.transpose(1, 2, 0) for r in routes]), device=device
        )
        self.side = torch.arange(len(routes), device=device)

    def apply(self, q, length, arms):
        x = q[:, self.q]
        idx = (
            torch.searchsorted(self.grid, x.contiguous(), right=True)
            .sub(1)
            .clamp(0, len(self.grid) - 2)
        )
        t = (x - self.grid[idx]).unsqueeze(-1)
        a, b, c, d = self.coeff[self.side, idx].unbind(-1)
        length[:, self.rows] = ((a * t + b) * t + c) * t + d
        arms.index_fill_(1, self.rows.flatten(), 0.0)
        arms[:, self.rows, self.v[:, None]] = -((3 * a * t + 2 * b) * t + c)


class Compression:
    def __init__(self, tissue, rig, device):
        from high_knee import ONSET, PEAK, RADIUS, scale

        self.rig = rig
        self.ids = torch.tensor([r[:2] for r in tissue.pairs], device=device).flatten()
        self.mask = rig.anc[self.ids]
        self.offset = torch.tensor(
            np.array([[r[2], [0, -RADIUS, 0]] for r in tissue.pairs]).reshape(-1, 3),
            device=device,
        )
        self.radius = torch.tensor(
            [r[3] for r in tissue.pairs], device=device, dtype=torch.double
        )
        self.stiffness = tissue.mass / (scale(ONSET) - scale(PEAK)) ** 1.5

    def apply(self, p, axis):
        pose = p[:, self.ids]
        points = pose[:, :, 0] + mv(pose[:, :, 1:].mT, self.offset)
        diff = points[:, ::2] - points[:, 1::2]
        length = diff.norm(dim=-1)
        depth = (self.radius - length).relu()
        force = self.stiffness * depth.pow(1.5)
        load = diff * (force / length).unsqueeze(-1)
        J = self.rig.point(axis, points, self.mask)
        return mv((J[:, ::2] - J[:, 1::2]).mT, load).sum(1), force, 0.4 * force * depth


class Unilateral:
    """Newton active set for simultaneous end stops and shoulder separation."""

    def __init__(self, stops, put, device):
        self.q = torch.tensor(stops.q, device=device)
        self.bounds = put(stops.bounds)
        self.ids = torch.tensor(stops.ids, device=device)
        self.basis = put(stops.basis)
        self.clearance = stops.clearance

    def rows(self, q, v, P, h, normal, gap):
        pos = q[:, self.q]
        g = torch.cat(
            [
                pos - self.bounds[:, 0] - 1e-10,
                self.bounds[:, 1] - pos - 1e-10,
                gap - self.clearance,
            ],
            1,
        ).relu()
        basis = self.basis.expand(len(q), -1, -1)
        J = torch.cat([basis, -basis, normal], 1)
        return J @ P, -(g + h * mv(J, v)) / h**2


def hinge_step(H, r, a, ids, rhs, lam, h, solve):
    """Apply signed coordinate rows without a dense batch of hinge matrices.

    Shoulder separation and all complementarity conditions are still checked
    on the full system. A failed proposal always takes the coupled KKT path.
    """
    x = a[:, ids, 0]
    violation = rhs[:, :-2] - torch.cat([x, -x], 1)
    diag = H.diagonal(dim1=-2, dim2=-1)[:, ids]
    merit = violation + lam[:, :-2] / torch.cat([diag, diag], 1)
    mask = merit * h * h > 1e-12
    lower, upper = mask.chunk(2, 1)
    lo, hi = (mask * violation).chunk(2, 1)
    active = torch.zeros_like(a[:, :, 0], dtype=torch.bool)
    active[:, ids] = lower | upper
    target = torch.zeros_like(a)
    target[:, ids, 0] = lo - hi
    K = torch.where(
        active[:, :, None], torch.eye(H.shape[-1], dtype=H.dtype, device=H.device), H
    )
    dx, status = solve(K, torch.where(active[:, :, None], target, -r))
    f = (H @ dx + r)[:, ids, 0]
    return (
        a + dx,
        torch.cat([f * lower, -f * upper, torch.zeros_like(lam[:, -2:])], 1),
        status,
    )


def constrained_step(H, r, a, J, rhs, lam, h, solve=None, ids=None):
    if ids is not None:
        return hinge_step(H, r, a, ids, rhs, lam, h, solve)
    # Pad inactive rows with unit pivots. Overflow fails certification.
    violation = rhs - mv(J, a.squeeze(-1))
    merit = violation + lam * (J.square() / H.diagonal(dim1=-2, dim2=-1)[:, None]).sum(
        -1
    )
    values, idx = merit.topk(min(24, J.size(1)), dim=1)
    on = values * h * h > 1e-12
    C = J.gather(1, idx[:, :, None].expand(-1, -1, J.size(2))) * on[:, :, None]
    K = torch.cat(
        [torch.cat([H, -C.mT], 2), torch.cat([C, torch.diag_embed((~on).to(H))], 2)], 1
    )
    b = torch.cat([-r, (violation.gather(1, idx) * on).unsqueeze(-1)], 1)
    sol, info = (solve or torch.linalg.solve_ex)(K, b)
    n = H.size(1)
    return a + sol[:, :n], torch.zeros_like(lam).scatter(1, idx, sol[:, n:, 0]), info
