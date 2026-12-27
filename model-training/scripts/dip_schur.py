"""Per-substep condensation of the two compliant scapulothoracic contacts."""

from collections import Counter

import torch
from dip_dynamics import N, projected_step
from rib_elastic import K_N_M


def pressure(gap, compliance, active, hard):
    """Soft rows solve for compression, hard rows enforce exact separation."""
    eye = torch.eye(2, dtype=gap.dtype, device=gap.device)
    scale = torch.where(hard, 1.0, active.to(gap) * K_N_M)
    system = eye * (~hard) + scale * compliance
    return torch.linalg.solve_ex(system, scale * gap)


class ShoulderUpdate:
    def __init__(self, stats, velocity):
        self.stats = stats
        self.velocity = velocity
        self.ready = False

    def seed(self, H, a, foot, lam, free, sliding, gap, status):
        # The last foot tangent is exact on the sticking / free branches.
        # On sliding branches it only proposes a solution for verification.
        self.H = H
        self.rhs = H @ a - foot
        self.reactions = lam
        self.regime = (free, sliding)
        self.active = gap > 0
        self.status = status
        self.ready = False

    def factor(self, J, rhs):
        vals, idx = self.reactions[:, :-2].topk(min(24, J.size(1) - 2), dim=1)
        on = vals > 0
        self.hard = (self.reactions[:, -2:] > 0).unsqueeze(-1)
        if (
            (self.status != 0).any()
            | ((self.reactions[:, :-2] > 0).sum(1) > on.sum(1)).any()
        ).item():
            return False
        self.idx = idx
        self.on = on
        C = J.gather(1, idx[:, :, None].expand(-1, -1, N)) * on[:, :, None]
        matrix = torch.cat(
            (
                torch.cat((self.H, -C.mT), 2),
                torch.cat((C, torch.diag_embed((~on).to(C))), 2),
            ),
            1,
        )
        self.stats["factorizations"] += 1
        lu, piv, info = torch.linalg.lu_factor_ex(matrix)
        if info.any().item():
            return False
        self.lu, self.piv = lu, piv
        b = torch.cat((self.rhs, (rhs.gather(1, idx) * on).unsqueeze(-1)), 1)
        self.base = torch.linalg.lu_solve(lu, piv, b)
        self.ready = True
        return True

    def attempt(self, data, planes, h):
        self.stats["attempts"] += 1
        J, rhs = planes
        if not self.ready and not self.factor(J, rhs):
            self.stats["factor_reject"] += 1
            return None
        tissue = data[:, -3:-1]
        hard = self.hard
        L = torch.where(hard, J[:, -2:], tissue[:, :, :N])
        target = torch.where(hard, rhs[:, -2:, None], tissue[:, :, N:])
        direction = data[:, -5:-3, :N]
        loads = torch.cat(
            (direction.mT, direction.new_zeros(len(J), self.idx.size(1), 2)), 1
        )
        W = torch.linalg.lu_solve(self.lu, self.piv, loads)
        force, info = pressure(
            target - L @ self.base[:, :N], L @ W[:, :N], self.active, hard
        )
        solution = self.base + W @ force
        for iteration in range(4):
            a = solution[:, :N, 0]
            lam = torch.zeros_like(rhs).scatter(
                1, self.idx, solution[:, N:, 0] * self.on
            )
            compression = tissue[:, :, N:] - tissue[:, :, :N] @ a[:, :, None]
            lam[:, -2:] = torch.where(
                hard, force - K_N_M * compression.relu(), 0
            ).squeeze(-1)
            # Re-evaluate the original cone projections, all unilateral rows
            # (including both hard separation rows), and residual power.
            _, _, res, status = projected_step(
                data,
                None,
                None,
                None,
                corrections=0,
                initial=a,
                unilateral=(J, rhs, h, None),
                initial_lam=lam,
                regime=self.regime,
            )
            same = ((compression > 0) == self.active).all((1, 2))
            certified = (
                same
                & (info == 0)
                & (status == 0)
                & (res.abs().amax(1) < 1e-9)
                & ((res * self.velocity).sum(1).abs() < 1e-9)
                & torch.isfinite(solution).all((1, 2))
                & (force >= 0).all((1, 2))
            )
            if certified.all().item():
                self.stats["accepted"] += 1
                return a, None, res, status
            if iteration == 3 or not (same & (status == 0) & (info == 0)).all().item():
                self.stats["equation_reject"] += 1
                return None
            # Correct only the failing columns using the same factorization.
            correction = torch.cat((-res, torch.zeros_like(solution[:, N:, 0])), 1)
            correction.masked_fill_(certified[:, None], 0)
            dx = torch.linalg.lu_solve(self.lu, self.piv, correction.unsqueeze(-1))
            rhs_gap = torch.where(hard, target - L @ solution[:, :N], 0) - L @ dx[:, :N]
            rhs_gap.masked_fill_(certified[:, None, None], 0)
            df, info = pressure(rhs_gap, L @ W[:, :N], self.active, hard)
            solution = solution + dx + W @ df
            force = force + df
            self.stats["refinements"] += 1


def enable_schur(batch):
    if not batch.lifters:
        raise ValueError("requires athlete contact model")
    batch.schur_stats = Counter()
    return batch.schur_stats


def compare_substep(stats, trial, reference, limits):
    """Reference always advances. Only compare pairs certified on both paths."""
    q, v, valid = trial
    accepted = (reference.errors < limits).all(1)
    stats["validity_mismatch"] += int((valid != accepted).sum())
    mask = valid & accepted
    stats["paired_lanes"] += int(mask.sum())
    for k, diff in [
        ("max_substep_q", q - reference.q),
        ("max_substep_v", v - reference.v),
    ]:
        stats[k] = max(stats[k], float(diff.abs().masked_fill(~mask[:, None], 0).max()))
