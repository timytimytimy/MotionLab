"""Direct recurrent actuator PPO. Uses the same actor and probability law for every stage."""

import torch

from motionlab.models.short_history import Value
from .guided_ppo import fit_value
from .ppo import optimize
from .readout_ppo import episode_gae
from .sampling import Rollout


class RecurrentPPO:
    def __init__(
        self, actor, critic_width, *, lr=2e-7, seed=0, horizon=16, epochs=2, kl=0.025
    ):
        self.actor = actor
        if not all(p.requires_grad for p in actor.parameters()):
            raise ValueError("Expected an unfrozen policy")
        self.horizon, self.epochs, self.kl = horizon, epochs, kl
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.critic = Value(critic_width).to(next(actor.parameters()))
        self.opt = torch.optim.Adam(actor.parameters(), lr=lr, eps=1e-9)
        self.value_opt = torch.optim.Adam(self.critic.parameters(), lr=3e-4)

    def state(self):
        return dict(
            opt=self.opt.state_dict(),
            value_opt=self.value_opt.state_dict(),
            critic=self.critic.state_dict(),
        )

    def restore(self, s):
        self.opt.load_state_dict(s["opt"])
        self.value_opt.load_state_dict(s["value_opt"])
        self.critic.load_state_dict(s["critic"])

    def update(
        self,
        state,
        condition,
        features,
        mean,
        white,
        sigma,
        duration,
        terminal,
        reward,
        *,
        vectorized=True,
        executed=None,
    ):
        with torch.no_grad():
            n = len(state)
            if n == 0 or duration[n:].any():
                raise ValueError("Incomplete active episode")
            alive = duration[:n] > 0
            value = torch.zeros_like(reward)
            x = features[alive].to(torch.float32)
            value[:n][alive] = self.critic(x).to(value)
            gae = episode_gae(reward, value, duration, terminal)
            target = (gae + value)[:n][alive].float()
            signal = gae[:n][alive]
            weights = torch.zeros_like(gae[:n])
            sd = signal.std(unbiased=False)
            weights[alive] = (signal - signal.mean()) / sd.clamp_min(1e-8)
            context = dict(decision_advantage=weights)
            if hasattr(self.actor, "replay_window"):
                if executed is None or executed.shape != mean.shape:
                    raise ValueError("Missing issued controls")
                torch.testing.assert_close(
                    executed,
                    (mean + white[:n] * sigma).clamp(0, 1),
                    rtol=1e-6,
                    atol=1e-7,
                )
                context["executed"] = executed
            batch = Rollout(
                state,
                condition,
                mean,
                white[:n],
                alive,
                context,
                sigma,
            )
        before, after = fit_value(self.critic, self.value_opt, (x, target), self.epochs)
        out = optimize(
            self.actor,
            self.opt,
            batch,
            epochs=self.epochs,
            max_kl=self.kl,
            horizon=self.horizon,
            vectorized=vectorized,
        )
        out.update(
            value_before=before,
            value_after=after,
            adv_std=float(sd),
            decisions=int(alive.sum()),
        )
        return out
