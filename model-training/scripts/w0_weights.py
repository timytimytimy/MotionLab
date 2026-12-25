"""CPU-only, pinned W0 network contract. No training or KIT metrics."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import torch
from body_cpu import fixture
from muscle_supermimic.assets.robots.model_info import ModelInfo
from muscle_supermimic.rl.supermimic.networks import Critic, Policy, WorldModel

SHA = "b231d9bc15d4ca047465a8b66ac30755b9e6a2715652cd4c9ef2c9dcb5922c02"


def restore(file):
    with open(file, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("checkpoint hash")
        f.seek(0)
        ck = torch.load(f, map_location="cpu", weights_only=True)
    cfg = ck["cfg"]
    if (
        cfg.get("wm_structured", False)
        or cfg["run_name"] != "kit_n4096_euler_sgc100"
        or ck["iteration"] != 16000
    ):
        raise ValueError("model identity")
    wm = WorldModel(31, 354, 4, cfg["wm_hidden"], structured=False)
    pi = Policy(2141, 277, 354, cfg["enc_hidden"], cfg["dec_hidden"], cfg["latent_dim"])
    critic = Critic(2587, cfg["critic_hidden"])
    state = ck["wm"].copy()
    # Legacy compatibility in d629c12 runner.load for unstructured increments.
    if "inc_norm.mean" not in state:
        if any(k.startswith("inc_norm.") for k in state):
            raise ValueError("partial inc_norm")
        for k in ("mean", "var", "count"):
            state["inc_norm." + k] = state["out_norm." + k]
    for net, params in ((wm, state), (pi, ck["pi"]), (critic, ck["critic"])):
        net.load_state_dict(params, strict=True)
        for k, v in net.state_dict().items():
            if not torch.isfinite(v).all() or (k.endswith(".var") and (v < 0).any()):
                raise ValueError(k)
        net.eval()
    return wm, pi, critic, ck["sim_steps"]


def verify(file):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    wm, pi, critic, steps = restore(file)
    model = fixture(False).compile()
    info = ModelInfo(model)
    if len(info.indep_names) != 31 or model.nu != 354:
        raise ValueError("fixture dimensions")
    order = [model.actuator(i).name for i in range(model.nu)]

    def sample(norm):
        return norm.mean + torch.randn(4, len(norm.mean)) * norm.std()

    obs, goal, x = sample(pi.obs_norm), sample(pi.goal_norm), sample(critic.norm)
    u = pi(obs, goal)
    v = critic(x)
    body = (
        torch.tensor([[0.0, 0.0, 1.0]]).repeat(4, 1),
        torch.eye(3).repeat(4, 1, 1),
        torch.zeros(4, 3),
        torch.zeros(4, 3),
        torch.zeros(4, 31),
        torch.zeros(4, 31),
    )
    state, touch = wm.step(body, torch.full_like(u, 0.1), u)
    if (
        u.shape != (4, 354)
        or touch.shape != (4, 4)
        or v.shape != (4,)
        or not ((u >= 0) & (u <= 1)).all()
    ):
        raise ValueError("network contract")
    for t in (*state, wm.touch(touch), v, u):
        if not torch.isfinite(t).all():
            raise ValueError("nonfinite")
    grad = torch.autograd.grad(state[-1].square().mean(), u)[0]
    if not torch.isfinite(grad).all() or grad.norm() == 0:
        raise ValueError("gradient")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "networks.pt"
        nets = (wm, pi, critic)
        torch.save([m.state_dict() for m in nets], path)
        for net, sd in zip(nets, torch.load(path, weights_only=True), strict=True):
            with torch.no_grad():
                for p in net.parameters():
                    p.zero_()
            net.load_state_dict(sd, strict=True)
        check, other = wm.step(body, torch.full_like(u, 0.1), pi(obs, goal))
        for a, b in zip(
            (*state, touch, u, v),
            (*check, other, pi(obs, goal), critic(x)),
            strict=True,
        ):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    return dict(
        checkpoint=SHA,
        torch=torch.__version__,
        steps_metadata=steps,
        parameters={
            k: sum(p.numel() for p in m.parameters())
            for k, m in zip(["wm", "pi", "critic"], nets)
        },
        order_sha256=hashlib.sha256("\n".join(order).encode()).hexdigest(),
        local_actions=len(order),
        independent=len(info.indep_names),
        synthetic_batch=4,
        reload_exact=True,
        gradient_nonzero=True,
        kit_evaluated=False,
    )


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
