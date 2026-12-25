"""Recompute the original decoder's observation contract, isolating new physical signals."""

import torch
from command_actor import check
from live_feedback import TERMS, Bridge


class Compatible(Bridge):
    @torch.no_grad()
    def infer(self, s, obs, prev, request, *, saved_touch=None):
        projection, physical, local = self.read(s, obs, prev, saved_touch=saved_touch)
        legacy = torch.cat(projection, -1)
        measured = torch.cat(physical, -1)
        check(legacy, 2141)
        check(measured, 2141)
        action = self.actor.legacy_forward(legacy, request, *local)
        check(action, 438)
        if (action < 0).any() or (action > 1).any():
            raise ValueError("excitation")
        return action, dict(zip(TERMS, physical, strict=True)), local
