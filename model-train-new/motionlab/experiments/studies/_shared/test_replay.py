"""Optional integration test using a local Web export, without sharing the motion."""

import os
import unittest
from pathlib import Path

import numpy as np
import torch

from motionlab.body.physics import model
from motionlab.evaluation.validation import evaluate
from motionlab.experiments.studies._shared.environment import PERIOD, Batch
from motionlab.experiments.studies._shared.network import Agent, synergy


class PhysicsReplay(unittest.TestCase):
    @torch.no_grad()
    def test_training_and_independent_replay_agree(self):
        data = Path(os.environ.get("MOTIONLAB_DATA", "runs/verified/web.npz"))
        if not data.is_file():
            self.skipTest("build private Web library before running MuJoCo replay")
        raw = dict(np.load(data))
        raw["reset"] = raw["reset"][raw["reset"][:, 0] == 160]
        m = model()
        torch.manual_seed(7)
        net = Agent(synergy(m, raw["stand"]))
        env = Batch(m, raw, 17, n=1)
        commands, depth, foot = [], [], []
        for _ in range(80):
            cmd = net(env.obs())[0].clip(0, 1).numpy()
            _, done, *_ = env.step(cmd)
            if done[0]:
                break
            commands.append(cmd[0])
            depth.append(env.current["depth"][0])
            foot.append(np.linalg.norm(env.current["foot"][0], axis=1).max())
        self.assertGreater(len(commands), 10)
        initial = np.r_[raw["stand"], np.zeros(m.nv), raw["activation"]]
        result = evaluate(
            {"period": PERIOD, "initial": initial},
            lambda d, x, i: commands[min(i, len(commands) - 1)],
            reps=1,
            m=m,
        )
        np.testing.assert_allclose(
            result["metrics"][: len(depth), 2], depth, atol=1e-9, rtol=0
        )
        np.testing.assert_allclose(
            result["metrics"][: len(depth), 3], foot, atol=1e-9, rtol=0
        )
