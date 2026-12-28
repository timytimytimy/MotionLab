"""Stream strict native trajectories across PPO cuts without replaying invalid tails."""

import numpy as np
import torch

from motionlab.tasks.squat_progress import BLOCK, Progress
from motionlab.tasks.squat_observation import Perception
from motionlab.training.online import gae


class SquatRollout:
    def __init__(self, world, initial, reference, seed):
        self.world = world
        self.sensor = Perception(world.m, initial, world.lanes)
        self.start = np.tile(initial, (world.lanes, 1))
        self.rng = torch.Generator().manual_seed(seed)
        self.progress = Progress(world.lanes, reference)
        self.world.start(self.start)
        self.spent = 0
        self.failure_counts = np.zeros(6, dtype=int)

    def observe(self):
        x = self.world.x
        return torch.from_numpy(self.sensor.read(x)), torch.from_numpy(
            self.sensor.privileged(x, self.progress)
        )

    def advance(self, action, selected, count=BLOCK):
        n = self.world.lanes
        progress = self.progress
        duration = np.zeros(n)
        reward = np.zeros(n)
        for _ in range(count):
            active = selected & ~progress.finished
            if not active.any():
                break
            _, measures = self.world.step(action, active=active)
            loads = self.world.loads[:, :, :2].mean(1)
            self.sensor.record(
                active, measures.numpy()[:, :3], self.world.foot_delta, loads
            )
            change, _ = progress.tick(active, self.world.x, measures, loads)
            h = measures.numpy()
            # First failing record can trip more than one gate.
            self.failure_counts += np.column_stack(
                (
                    h[:, 8] < 0,
                    (abs(h[:, :2]) >= 30).any(1),
                    h[:, 3] >= 30,
                    h[:, 9] < 0.7,
                    h[:, 10] <= 0,
                    h[:, 11] >= 1,
                )
            )[active].sum(0)
            duration += active
            reward += change
        self.sensor.end_interval(selected, self.world.x, action.numpy())
        self.spent += int(duration.sum())
        return duration, reward

    def reset(self, rows):
        self.world.reset_lanes(rows, self.start[rows])
        self.sensor.reset(rows)
        self.progress.reset(rows)

    @torch.no_grad()
    def collect(self, actor, critic, target, *, final):
        """Count actual 10 ms ticks. Carry up to 3 ticks over a cut; never stretch an action."""
        n = self.world.lanes
        trajectory = []
        completed = []
        self.failure_counts.fill(0)
        ls0 = actor.log_std.detach().clone()
        slots = 0
        while (left := target - self.spent) > 0:
            if left < BLOCK and not final:
                break
            selected = np.arange(n) < max(1, left // BLOCK)
            obs, extra = self.observe()
            full = torch.cat((obs, extra), -1)
            mu = actor(obs)
            value = critic(full)
            z = mu + ls0.exp() * torch.randn(mu.shape, generator=self.rng)
            duration, reward = self.advance(actor.excite(z), selected, min(left, BLOCK))
            slots += n * BLOCK
            p = self.progress
            trajectory.append(
                (
                    full,
                    mu,
                    z,
                    value,
                    torch.from_numpy(duration).float(),
                    torch.from_numpy(reward).float(),
                    torch.from_numpy(p.finished.copy()),
                )
            )
            ids = np.flatnonzero(p.finished)
            if len(ids):
                completed.append(
                    np.column_stack(
                        (
                            p.ticks[ids],
                            p.peak[ids],
                            p.at[ids],
                            p.brake[ids],
                            p.rise[ids],
                            p.hits[ids],
                            p.scores[ids],
                        )
                    )
                )
                self.reset(ids)
        obs, old, z, value, duration, reward, done = map(
            torch.stack, zip(*trajectory, strict=True)
        )
        last = critic(torch.cat(self.observe(), -1))
        adv = gae(reward, value, duration / BLOCK, done, last)
        valid = duration > 0
        clean = [v[valid] for v in (obs, old, z, adv, value + adv)]
        full, old, z, advantages, returns = clean
        action = actor.excite(z)
        delta = action - actor.excite(old)
        edge = torch.as_tensor(
            (self.start[0, -354:] <= 1e-5) | (self.start[0, -354:] >= 1 - 1e-5)
        )
        report = dict(
            steps=self.spent * 5,
            batch_steps=int(duration.sum()) * 5,
            slots=slots,
            decisions=len(full),
            padding=valid.numel() - len(full),
            budget_carry=target - self.spent,
            attempts=int(done.sum()),
            hits=0,
            mean_target=returns.mean().item(),
            gates=dict(
                zip(
                    ("limit", "horizontal", "feet", "head", "support", "other"),
                    self.failure_counts.tolist(),
                    strict=True,
                )
            ),
            noise_rms=delta.square().mean().sqrt().item(),
            edge_channels=int(edge.sum()),
            edge_noise_rms=delta[:, edge].square().mean().sqrt().item()
            if edge.any()
            else 0.0,
            edge_max_delta=delta[:, edge].abs().max().item() if edge.any() else 0.0,
            boundary_fraction=((action < 0.001) | (action > 0.999))
            .float()
            .mean()
            .item(),
        )
        if completed:
            a = np.vstack(completed)
            report.update(
                hits=int(a[:, 5].sum()),
                mean_ticks=a[:, 0].mean(),
                mean_peak_mm=a[:, 1].mean(),
                max_peak_mm=a[:, 1].max(),
                peak_sd_mm=a[:, 1].std(),
                peak_tick_sd=a[:, 2].std(),
                mean_brake=a[:, 3].mean(),
                mean_rise_mm=a[:, 4].mean() * 400,
                max_rise_mm=a[:, 4].max() * 400,
                reached=int((a[:, 1] >= 400).sum()),
                mean_reward=a[:, 6:].sum(1).mean(),
                rewards=a[:, 6:].mean(0).tolist(),
                physical_failures=int((a[:, -1] < 0).sum()),
            )
        return (full, old, z, ls0, advantages, returns), report
