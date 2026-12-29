"""Fast regression checks for mixed-body correction and physical holdouts."""

import unittest

import numpy as np
from motionlab.data.feedback import local_policy
from .cohort import protocol, TRAIN, BLIND, CHECK
from .identify import regularization
from .mixed import arrange


class CorrectionTest(unittest.TestCase):
    def test_identical_budget_and_noise(self):
        ids, sig = arrange(18, 6, 66301, 0.0005, 0.008)
        only, common = arrange(18, 6, 66301, 0.0005, 0.008, True)
        self.assertEqual(set(ids), set(range(18)))
        self.assertEqual(set(only), {0})
        np.testing.assert_array_equal(sig, common)
        # The validation fold always contains examples from every body.
        self.assertEqual(len(set(np.repeat(ids, 6)[::3])), 18)
        for row in sig.reshape(18, 6):
            np.testing.assert_allclose(np.sort(row), np.geomspace(0.0005, 0.008, 6))

    def test_order_of_physical_groups_does_not_erase_a_fit(self):
        rng = np.random.default_rng(9)
        inputs = rng.normal(size=(11, 12 + 6 * 7, 9))
        outputs = 0.4 * inputs + 0.13 * rng.normal(size=inputs.shape)
        data = dict(X=inputs, Y=outputs, B=rng.normal(size=(11, 2, 9)))
        order = np.r_[
            np.arange(12), np.arange(12, len(inputs[0])).reshape(7, 6)[::-1].ravel()
        ]
        reverse = dict(X=inputs[:, order], Y=outputs[:, order], B=data["B"])
        for mode in ("cv", "uncertainty"):
            reg, _ = regularization(data, 12, mode)
            reversed_reg, _ = regularization(reverse, 12, mode)
            np.testing.assert_array_equal(reg, reversed_reg)
            np.testing.assert_allclose(
                local_policy(data, ridge=reg),
                local_policy(reverse, ridge=reversed_reg),
                atol=1.0e-12,
                rtol=0,
            )
        with self.assertRaises(ValueError):
            local_policy(data, ridge=np.zeros((11, 1, 1)))

    def test_holdout_is_never_available_for_correction(self):
        for width in (450, 470):
            table = protocol(width)
            self.assertEqual(set(table), set(TRAIN + CHECK + BLIND))
            self.assertEqual(len(table["test"]), 68)
            self.assertEqual(len(table["outside"]), 36)
            self.assertEqual(len(table["interior"]), 30)
            self.assertEqual(len(table["span"]), 60)
            self.assertEqual(len(table["wings"]), 36)
            self.assertEqual(
                len(set(sum(table.values(), []))), sum(map(len, table.values()))
            )


class AdditionalBodies(unittest.TestCase):
    def test_expansion_disjoint_and_symmetric(self):
        from .cohort import correction_roster
        from .turnout import validate

        table = correction_roster()
        self.assertEqual(len(table["extended"]), 192)
        self.assertEqual(len({v.split("-", 1)[1] for v in table["extended"]}), 64)
        self.assertFalse(set(table["extended"]) & set(sum(protocol().values(), [])))
        validate([25.0, 26.0], 64, "extended")
        for invalid in ([22.5], [27.5], [25, 25]):
            with self.assertRaises(ValueError):
                validate(invalid, 20, "extended")
        with self.assertRaises(ValueError):
            validate([25], 3, "test")

    def test_cumulative_feedback_counts_each_trajectory_once(self):
        from .relearn import joint_data

        def block(seed, angles):
            meta = dict(seed=seed, tags=["a", "b"], angle=angles, samples="hash")
            batch = dict(
                subject=np.array([0, 1]),
                sigma=np.array([0.001, 0.001]),
                valid=np.array([[True, False], [False, True]]),
                X=np.arange(8).reshape(2, 2, 2),
                Y=np.arange(8, 16).reshape(2, 2, 2),
            )
            return meta, batch, np.array([1, 2])

        base = block(1, [25, 25])
        overlap = block(1, [25, 26])
        repeat = block(2, [25, 25])
        joined, group, records = joint_data(base, [overlap, repeat])
        self.assertEqual([r["rows"] for r in records], [2, 1, 2])
        self.assertEqual([r["valid"] for r in records], [2, 1, 2])
        np.testing.assert_array_equal(group, [1, 2, 2, 1, 2])
        for key in ("X", "Y", "valid"):
            np.testing.assert_array_equal(joined[key], base[1][key][:, [0, 1, 1, 0, 1]])
        with self.assertRaises(ValueError):
            joint_data(base, [base])

    def test_matching_keeps_style_counts_and_pairs_across_angles(self):
        from .visits import matched

        roster = {"rollin": [], "extended": []}
        pool = []
        for group in range(3):
            for name, n in zip(roster, [4 + group, 5 - group], strict=True):
                for i in range(n):
                    tag = f"{name}-{group}-{i}"
                    roster[name].append(tag)
                    pool.extend((group, tag, a) for a in (25, 26) if i or a == 25)
        cells = matched(pool, roster, 74)
        self.assertEqual(matched(pool[::-1], roster, 74), cells)
        for name in roster:
            r = cells[name + "-25"]
            self.assertEqual([g for g, _, _ in r], [0] * 3 + [1] * 3 + [2] * 2)
            self.assertEqual([(g, t, 26) for g, t, _ in r], cells[name + "-26"])
            self.assertTrue(all(tag.startswith(name) for _, tag, _ in r))
        with self.assertRaises(ValueError):
            matched(pool * 2, roster, 74)
        with self.assertRaises(ValueError):
            matched([r for r in pool if r[0] != 1], roster, 74)
