"""Matched exploration with observed exogenous codes and conditional PPO ratios."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from squat_transfer import human
from torch import nn
from torch.distributions import Normal
from whole_body_ab import JointPolicy, Motion, Trial, sample, update
from whole_body_course import reference

ARMS = {
    "prior": (math.exp(-7), 0, 0),
    "i005": (0.005, 0, 0),
    "i01": (0.01, 0, 0),
    "i03": (0.03, 0, 0),
    "i05": (0.05, 0, 0),
    "t50": (0.01, 50, 0),
    "t100": (0.01, 100, 0),
    "t200": (0.01, 200, 0),
    "s32": (0.01, 0, 32),
    "s64": (0.01, 0, 64),
    "s128": (0.01, 0, 128),
    "both": (0.01, 100, 64),
}


def code(seed, width, ms):
    z = (
        np.random.default_rng(seed)
        .standard_normal((301, 438), dtype=np.float32)[:, :width]
        .copy()
    )
    if ms:
        rho = math.exp(-10 / ms)
        for i in range(1, len(z)):
            z[i] = rho * z[i - 1] + math.sqrt(1 - rho**2) * z[i]
    return z


def modes(sd):
    # Learn a low-rank starting basis from the adapted decoder and added heads.
    w = torch.block_diag(
        *(
            sd["teacher." + key + ".weight"].cpu()
            for key in ("pi.dec.8", "hand.2", "shoulder.2")
        )
    )
    w = w[sd["teacher.order"].cpu()]
    w = w + sd["teacher.adapt.weight"][:, :438].cpu() @ w
    u, s, _ = torch.linalg.svd(w.double(), full_matrices=False)
    return (u[:, :128] * s[:128]).float()


class Explorer(JointPolicy):
    def configure(self, name, basis):
        self.amplitude, self.ms, self.rank = ARMS[name]
        self.width = self.rank or 438
        with torch.no_grad():
            self.net.log_std.zero_()
        if self.rank:
            self.mix = nn.Parameter(
                nn.functional.normalize(basis[:, : self.rank], dim=1)
            )
        self.z = None

    def condition(self, state, index, noisy):
        latent = self.z[index : index + 1] if noisy else state.new_zeros(1, self.width)
        return torch.cat((state, latent), 1)

    def forward(self, rows):
        base, value = super().forward(rows[:, : -self.width])
        z = rows[:, -self.width :]
        if self.rank:
            z = z @ nn.functional.normalize(self.mix, dim=1).T
        # All arms use the same conditional variance. An independent white
        # component keeps all 438 channels reachable even with a narrow code.
        scale = base.scale * self.amplitude
        return Normal(
            base.mean + math.sqrt(0.8) * scale * z, math.sqrt(0.2) * scale
        ), value


def run(args):
    torch.set_num_threads(1)
    root = args.root
    dev = args.device
    ck = torch.load(
        root / "whole/c3/progress/800.pt", map_location="cpu", weights_only=True
    )
    basis = modes(ck["policy"])
    trials = {}

    def load(name):
        if name not in trials:
            with (
                np.load(root / f"stance5/{name}.npz") as c,
                np.load(root / "squat/analysis.npz") as data,
            ):
                t = Trial(root / "track2/tracker.pt", c)
                ref = reference(c, data, 0.04)
                t.depth = 0.04
                t.goals, _ = human(ref, t.br)
                t.env.close()
                t.env.enable_contact()
                t.progressive = True
                trials[name] = (t, Motion(t.env.m, ref, ref))
        return trials[name]

    def new(name):
        p = Explorer(load("280-15")[0], True, 7)
        p.load_state_dict(ck["policy"])
        p.configure(name, basis)
        return p.to(dev)

    for arm in args.arms:
        out = args.out / arm
        out.mkdir(parents=True, exist_ok=False)
        start = time.monotonic()

        def log(out=out, start=start, arm=arm, **r):
            r.update(seconds=time.monotonic() - start, arm=arm)
            with (out / "log.jsonl").open("a") as f:
                f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)

        p = new(arm)
        # Fresh Adam for all arms: do not import moments estimated at the old scale.
        opt = torch.optim.Adam(
            [v for v in p.parameters() if v.requires_grad], lr=1e-5, eps=1e-5
        )
        log(sigma=p.amplitude, ms=p.ms, rank=p.rank)
        for epoch in range(args.updates):
            name = ("280-15", "400-30")[epoch % 2]
            batches = []
            n = i = 0
            while n < 100:
                p.z = torch.from_numpy(code([7, epoch, i, 0], p.width, p.ms)).to(dev)
                noise = code([7, epoch, i, 1], 438, 0)
                path = out / f"train-{epoch}-{i}.npz"
                batch, rep = sample(p, *load(name), True, noise, 100 - n, dev, path)
                log(train=epoch, episode=i, stance=name, **rep)
                n += rep["n"]
                i += 1
                batches.append(batch)
            old = p.net.log_std.detach().clone()
            mix = p.mix.detach().clone() if p.rank else None
            report = update(p, opt, batches)
            d = p.net.log_std.detach()
            log(
                update=(epoch + 1) * 100,
                offset_max=float(d.abs().max()),
                changed=int((d != old).sum()),
                sigma_channels=int(((d.exp() * p.amplitude) != p.amplitude).sum()),
                mix_change=float((p.mix.detach() - mix).norm()) if p.rank else 0.0,
                **report,
            )
            if epoch == args.updates - 1:
                path = out / "final.pt"
                torch.save(
                    {
                        "policy": p.state_dict(),
                        "optimizer": opt.state_dict(),
                        "arm": arm,
                        "updates": args.updates,
                    },
                    path,
                )
                check = new(arm)
                check.load_state_dict(
                    torch.load(path, map_location=dev, weights_only=True)["policy"]
                )
                with torch.no_grad():
                    x = batches[0][0][:4]
                    for attr in ("mean", "scale"):
                        torch.testing.assert_close(
                            getattr(check(x)[0], attr),
                            getattr(p(x)[0], attr),
                            rtol=0,
                            atol=0,
                        )
                p = check
            if (epoch + 1) % 2 == 0 or epoch == args.updates - 1:
                _, rep = sample(
                    p,
                    *load("165-0"),
                    True,
                    None,
                    300,
                    dev,
                    out / f"eval-{epoch + 1}.npz",
                )
                log(eval=(epoch + 1) * 100, stance="165-0", **rep)
        for t, _ in trials.values():
            t.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("arms", nargs="+", choices=ARMS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--updates", type=int, default=4)
    run(parser.parse_args())
