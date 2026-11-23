"""Finite-reference rank decisions, including ties and insufficient resolution."""

import unittest
import numpy as np
from assess_improvements import rank_threshold


class RankCalibrationTests(unittest.TestCase):
    def test_strict_threshold_matches_conservative_pvalues_with_ties(self):
        normal = np.array([-2., -1., 0., 0., 1., 2., 2., 2., 4.])
        scores = np.r_[normal, 100.]
        labels = np.r_[np.zeros(len(normal)), 1]
        probe = np.array([-3., -2., -.5, 0., 1., 2., 3., 4., 5.])
        pvalues = (1 + (normal[:, None] >= probe).sum(axis=0)) / (len(normal) + 1)
        for budget in [0., .01, .1, .2, .5, .9]:
            threshold = rank_threshold(labels, scores, budget)
            np.testing.assert_array_equal(probe > threshold, pvalues <= budget)

    def test_small_reference_cannot_resolve_one_percent(self):
        self.assertEqual(rank_threshold(np.zeros(50), np.arange(50), .01), float("inf"))
        self.assertEqual(rank_threshold(np.zeros(212), np.arange(212), .01), 210.)

    def test_anomaly_values_cannot_change_normal_threshold(self):
        labels = [0, 0, 0, 1]
        self.assertEqual(rank_threshold(labels, [1, 2, 3, -100], .5),
                         rank_threshold(labels, [1, 2, 3, 100], .5))

    def test_invalid_inputs_are_rejected(self):
        for labels, scores, budget in [([1], [0], .1), ([0], [float("nan")], .1),
                                      ([0], [0], 1.), ([2], [0], .1), ([0], [0, 1], .1)]:
            with self.assertRaises(ValueError):
                rank_threshold(labels, scores, budget)


if __name__ == "__main__":
    unittest.main()
