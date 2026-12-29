"""Gaussian innovations for continuous, low-rank muscle exploration.

PPO models the actual pre-clamp draw given the previous pre-clamp action and
the observation history. The subspace stays fixed for each comparison. No
teacher state or exploration memory is required by the deterministic policy.
"""

import math
import torch


class MotorNoise:
    def __init__(self, directions, *, share=0.0, rho=0.0):
        if not 0 <= share < 1 or not 0 <= rho < 1:
            raise ValueError("Expected a nonsingular covariance")
        if directions.ndim != 2 or not directions.is_floating_point():
            raise ValueError("Expected orthonormal columns")
        channels, rank = directions.shape
        if not channels or rank > channels or (rank == 0 and share):
            raise ValueError("Invalid exploration rank")
        eye = torch.eye(rank, device=directions.device, dtype=directions.dtype)
        if not torch.allclose(directions.T @ directions, eye, atol=1.0e-7):
            raise ValueError("Non-orthogonal exploration directions")
        self.basis = directions.detach().clone()
        self.share, self.rho = share, rho
        # Preserve expected squared norm on every decision, including the first.
        self.residual = math.sqrt(1 - share)
        self.parallel = math.sqrt(1 - share + share * channels / max(rank, 1))
        self.innovation = math.sqrt(1 - rho * rho)

    @torch.no_grad()
    def draw(self, white):
        """Map T x N x D iid innovations to unit mean channel variance."""
        if white.ndim != 3 or white.shape[-1] != len(self.basis) or not len(white):
            raise ValueError("Missing channel or episode axis")
        if self.share == self.rho == 0:
            return white
        modes = white @ self.basis if self.basis.shape[1] else white
        if self.rho:
            path = [modes[0]]
            for z in modes[1:]:
                path.append(self.rho * path[-1] + self.innovation * z)
            smooth = torch.stack(path)
        else:
            smooth = modes
        if not self.basis.shape[1]:
            return smooth
        return (
            white * self.residual
            + (smooth * self.parallel - modes * self.residual) @ self.basis.T
        )

    def whiten(self, delta, previous=None):
        """Whiten the conditional change in means on the SAME old action history."""
        if self.share == self.rho == 0:
            return delta
        modes = delta @ self.basis if self.basis.shape[1] else delta
        if self.rho:
            head = modes[:1]
            if previous is not None:
                prev = previous @ self.basis if self.basis.shape[1] else previous
                head = (head - self.rho * prev) / self.innovation
            innovations = torch.cat(
                [head, (modes[1:] - self.rho * modes[:-1]) / self.innovation]
            )
        else:
            innovations = modes
        if not self.basis.shape[1]:
            return innovations
        return (
            delta / self.residual
            + (innovations / self.parallel - modes / self.residual) @ self.basis.T
        )


def principal_modes(commands, rank):
    """Estimate a fixed orthogonal basis from training-only muscle excitations."""
    if (
        commands.ndim != 3
        or not 0 < rank < commands.shape[-1]
        or commands.shape[1] < 2
        or not torch.isfinite(commands).all()
    ):
        raise ValueError("Need finite episodes x time x excitations")
    centered = commands - commands.mean(1, keepdim=True)
    _, s, vh = torch.linalg.svd(centered.flatten(0, 1), full_matrices=False)
    if rank > len(s) or s[rank - 1] <= torch.finfo(s.dtype).eps * s[0]:
        raise ValueError("Deficient muscle variation")
    return vh[:rank].T.contiguous()
