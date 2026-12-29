"""Training-only sagittal reflection of the compact MyoFullBody tracking window.

This is an auxiliary actor loss on a second forward pass. The simulator executes
the original draw, and PPO only scores real observations and sampled actions.
"""

import torch

from motionlab.models.body_window import WINDOW


def counterparts(rows):
    ids = {row: i for i, row in enumerate(rows)}
    swap = {"side:r": "side:l", "side:l": "side:r", "side:mid": "side:mid"}
    try:
        permutation = [ids[(swap[row[0]], *row[1:])] for row in rows]
    except KeyError as exc:
        raise ValueError("Unpaired or inconsistent anatomical channels") from exc
    if len(ids) != len(rows) or any(
        permutation[j] != i for i, j in enumerate(permutation)
    ):
        raise ValueError("A reflection must undo itself")
    return permutation


class Sagittal:
    def __init__(self, actor):
        layout = actor.layout
        j, m = len(layout.joints), len(layout.muscles)
        if (j, m, actor.config["target_shape"]) != (31, 354, (10, 12)) or any(
            row[0] == "side:mid" for row in layout.muscles
        ):
            raise ValueError(
                "Expected the compact bilateral 354-muscle tracking layout"
            )
        if not torch.all(actor.center == 0) or not torch.all(actor.scale == 1):
            raise ValueError("Apply reflection before sensor normalization")
        side = counterparts(layout.joints)
        self.motor = torch.tensor(counterparts(layout.muscles))
        q = 7 + j
        sensors = q + 6 + j
        width = sensors + 2 * m + 4
        row = torch.arange(width)
        signs = torch.ones(width)
        # x forward, y lateral, z up. The free body's local x is lateral.
        # R' = diag(1,-1,1) R diag(-1,1,1); angular speed is local and axial.
        row[3:7] = torch.tensor([6, 5, 4, 3])
        signs[[1, q + 1, q + 4, q + 5]] = -1
        for start in (7, q + 6):
            row[start : start + j] = torch.tensor(side) + start
            for i, joint in enumerate(layout.joints):
                if joint[0] == "side:mid":
                    signs[start + i] = {
                        "axis:flex_extension": 1,
                        "axis:lat_bending": -1,
                        "axis:axial_rotation": -1,
                    }[joint[2]]
        for start in (sensors, sensors + m):
            row[start : start + m] = start + self.motor

        # Six standardized conditions followed by 8 markers, trunk, contacts.
        # Reverse toe yaw *after* undoing each side's own centering and scale.
        cond = torch.arange(126)
        scale = torch.ones(126)
        shift = torch.zeros(126)
        cond[4:6] = torch.tensor([5, 4])
        s, c = actor.body_scale[4:6], actor.body_center[4:6]
        scale[4:6] = s.flip(0) / s
        shift[4:6] = (c.flip(0) - c) / s
        marker = cond[6:].view(10, 12)
        marker[:8] = marker[[0, 1, 3, 2, 5, 4, 7, 6]]
        polar, axial = [1, -1, 1], [-1, -1, 1]
        scale[6:102] = torch.tensor(polar * 32)
        scale[102:114] = torch.tensor(polar * 2 + axial * 2)
        # Heel and toe XY offsets, vertical loads, binary contacts.
        marker[9] = marker[9, [4, 5, 6, 7, 0, 1, 2, 3, 9, 8, 11, 10]]
        scale[114:122:2] = -1
        self.index = torch.cat(
            [row + k * width for k in range(WINDOW)] + [cond + WINDOW * width]
        )
        self.scale = torch.cat((signs.repeat(WINDOW), scale))
        self.shift = torch.cat((torch.zeros(WINDOW * width), shift))
        if len(self.index) != actor.inputs or not torch.equal(
            self.index[self.index], torch.arange(actor.inputs)
        ):
            raise ValueError("Invalid tracking observation reflection")

    def reflect(self, x):
        return x.index_select(-1, self.index) * self.scale + self.shift

    def loss(self, mean, reflected):
        # Soft consistency in excitation coordinates; no enforcement at inference.
        return (reflected - mean.index_select(-1, self.motor)).square().sum(-1).mean()
