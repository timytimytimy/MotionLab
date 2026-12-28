"""Antithetic Gaussian policy draws and separately seeded execution errors."""

import torch


def exploration(mean, size, sigma, rng, paired, streams):
    if streams is not None:
        if size % len(streams):
            raise ValueError(
                "Each benchmark stream must cover the same number of pairs"
            )
        eps = torch.cat(
            [
                torch.randn(
                    (size // len(streams), mean.shape[-1]),
                    device=mean.device,
                    dtype=mean.dtype,
                    generator=g,
                )
                for g in streams
            ]
        )
    elif sigma:
        eps = torch.randn(
            (size, mean.shape[-1]), device=mean.device, dtype=mean.dtype, generator=rng
        )
    else:
        eps = torch.zeros_like(mean[:size])
    return torch.cat((eps, -eps)) if paired else eps


def execution(command, size, sigma, rng, paired):
    if not sigma:
        return command
    error = torch.randn(
        (size, command.shape[-1]),
        device=command.device,
        dtype=command.dtype,
        generator=rng,
    )
    if paired:
        error = error.repeat(2, 1)
    return (command + sigma * error).clamp(0, 1)


def fill_queue(noise, pairs, streams):
    """Draw the whole logical batch before the order of retirements is known."""
    if pairs % len(streams):
        raise ValueError("Invalid exploration stream count")
    for row in noise:
        for target, g in zip(row[:pairs].chunk(len(streams)), streams, strict=True):
            target.normal_(generator=g)
        torch.neg(row[:pairs], out=row[pairs:])
