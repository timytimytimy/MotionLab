"""Captured inference for the trainable 438-channel actor."""

import torch


class GraphInference:
    """Fixed addresses for capture. Clone outputs before retaining rollout history."""

    @torch.no_grad()
    def __init__(self, policy, x):
        self.policy = policy
        self.x = x.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                policy.parameters_for_action(self.x)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.result = policy.parameters_for_action(self.x)

    @torch.no_grad()
    def __call__(self, x):
        if (
            x.shape != self.x.shape
            or x.dtype != self.x.dtype
            or x.device != self.x.device
        ):
            raise ValueError("capture mismatch")
        self.x.copy_(x)
        self.graph.replay()
        return tuple(z.clone() for z in self.result)

    def distribution(self, policy, x):
        if policy is not self.policy:
            raise ValueError("captured a different policy")
        mu, std, v = self(x)
        return torch.distributions.Normal(mu, std, validate_args=False), v
