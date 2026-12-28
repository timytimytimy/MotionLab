"""The pairing rules do not depend on local motion assets."""

import unittest
from copy import deepcopy

from .report import pairs, validate_pair


class Evidence(unittest.TestCase):
    def test_no_missing_or_duplicated_disturbances(self):
        rows = [dict(test="clean", seed="0", success="1")]
        for seed in [5, 6]:
            for mode in ["live", "playback_control"]:
                rows.append(
                    dict(
                        test=mode,
                        seed=str(seed),
                        success=int(mode == "live"),
                        sigma=0.001,
                    )
                )
        self.assertEqual(pairs(rows, 5, 2, 0.001), ([1, 1], 0))
        for bad in [rows[:-1], rows + rows[-1:], rows[:-1] + rows[-2:-1]]:
            with self.assertRaises(ValueError):
                pairs(bad, 5, 2, 0.001)

    def test_exposure_and_parent_must_match(self):
        c = dict(
            options=dict(lanes=12, updates=8, kl=0.025),
            period=461,
            block=4,
            gamma=0.995,
            gae_lambda=0.95,
            clip=0.2,
            inputs=dict(score=None, parent="current"),
            environment={},
        )
        log = [
            dict(update=u, epochs_accepted=2, steps=27660, kl=0.02, initial_kl=0.0)
            for u in range(1, 9)
        ]
        arm = [
            c,
            dict(steps=221280, accepted=16),
            log,
            [dict(update=u) for u in (0, 1, 4, 8)],
        ]
        compare = deepcopy(arm)
        compare[0]["inputs"]["score"] = {"states": "verified"}
        validate_pair(arm, compare)
        for bad in ("budget", "policy", "kl", "parent"):
            mutant = deepcopy(compare)
            if bad == "budget":
                mutant[1]["steps"] -= 1
            if bad == "policy":
                mutant[2][0]["initial_kl"] = 0.1
            if bad == "kl":
                mutant[2][-1]["kl"] = 0.05
            if bad == "parent":
                mutant[0]["inputs"]["parent"] = "old"
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_pair(arm, mutant)
