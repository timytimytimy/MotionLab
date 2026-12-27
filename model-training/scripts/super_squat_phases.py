"""Exact reset roles for a batch of squat worlds, without modifying rollout states."""

import torch

ROLES = ("standing", "descent", "braking", "bottom", "ascent")
QUOTAS = (4, 4, 5, 5, 2)


def assignments(count, device):
    if count < 20 or count % 20:
        raise ValueError("five phase sampling needs multiples of 20 worlds")
    return torch.tensor(
        [i for i, n in enumerate(QUOTAS) for _ in range(n)] * (count // 20),
        device=device,
    )


def phase_masks(m):
    """Partition by pelvis descent fraction and direction. Use the first two repeated cycles so every reset has recovery time."""
    eligible = torch.zeros((5, m.num_frames), device=m.root_p.device, dtype=torch.bool)
    for start, length in zip(m.clip_start.tolist(), m.clip_len.tolist(), strict=True):
        if (length - 1) % 3:
            raise ValueError("expected three cycles")
        period = (length - 1) // 3
        heights = m.root_p[start : start + length, 2]
        if not torch.allclose(
            heights[:-1].reshape(3, period), heights[:period].expand(3, -1), atol=1e-5
        ):
            raise ValueError("unequal reference cycles")
        drop = heights[0] - heights[:period]
        if drop.max() <= 0:
            raise ValueError("missing squat")
        fraction = drop / drop.max()
        descending = torch.arange(period, device=drop.device) < drop.argmax()
        eligible[0, start] = True
        for k in (0, 1):
            span = slice(start + k * period, start + (k + 1) * period)
            eligible[1, span] = descending & (fraction >= 0.10) & (fraction < 0.75)
            eligible[2, span] = descending & (fraction >= 0.75) & (fraction < 0.99)
            eligible[3, span] = fraction >= 0.99
            eligible[4, span] = ~descending & (fraction >= 0.1) & (fraction < 0.99)
        if not eligible[:, start : start + period].any(1).all():
            raise ValueError("empty phase")
    return eligible


class PhaseSampler:
    def __init__(self, cmd, count):
        self.cmd = cmd
        m = cmd.motion
        self.roles = assignments(count, m.root_p.device)
        self.mask = phase_masks(m)
        self.events = []
        # Divide bin mass among its eligible frames, independently for each role.
        ids = m.frame_bin.expand(5, -1)
        counts = torch.zeros((5, m.num_bins), device=ids.device)
        counts.scatter_add_(1, ids, self.mask.float())
        self.scale = self.mask / counts.gather(1, ids).clamp_min(1.0)

    def reset(self, env_ids):
        cmd = self.cmd
        m = cmd.motion
        role = self.roles[env_ids]
        weights = self.scale * cmd.reset_probs()[m.frame_bin]
        frames = torch.multinomial(weights[role], 1).flatten()
        cmd.write_reference_state(env_ids, frames)
        cmd.start_bin[env_ids] = m.frame_bin[frames]
        self.events.append(torch.stack((env_ids, role, frames), -1).clone())
