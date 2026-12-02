"""Regression checks for the exact opponent distribution and parameter results."""

import unittest
from math import ceil, log1p

from model import hit_probability
from run_parameter_study import Q7, Q8, case, occupancy_state, tilt


class ParameterStudyTest(unittest.TestCase):
    def test_direct_occupancy_has_expected_inventory(self):
        self.assertEqual(occupancy_state(1, 13), [(9, 117, 1.0)])
        self.assertEqual(occupancy_state(5, 26), [(5, 104, 1.0)])
        with self.assertRaises(ValueError):
            occupancy_state(11, 0)

    def test_full_odds_tilt_stays_on_probability_simplex(self):
        for q in (Q7, Q8):
            for theta in (-0.3, 0.0, 0.3):
                shifted = tilt(q, theta)
                self.assertAlmostEqual(sum(shifted), 1.0)
                self.assertTrue(all(0 < p < 1 for p in shifted))

    def test_80_gold_baseline_and_88_gold_boundary(self):
        states = occupancy_state()
        baseline = case(80, states=states)
        self.assertAlmostEqual(baseline["arms"]["roll_at_level7"]["hit_rate"], 0.74438, places=4)
        self.assertAlmostEqual(baseline["arms"]["upgrade8_first"]["hit_rate"], 0.66314, places=4)
        self.assertLess(case(86, states=states)["difference_8_minus_7"]["hit_rate"], 0)
        self.assertGreater(case(88, states=states)["difference_8_minus_7"]["hit_rate"], 0)
        self.assertAlmostEqual(baseline["arms"]["upgrade8_first"]["mean_tier_5"], 2.86)
        self.assertAlmostEqual(baseline["arms"]["roll_at_level7"]["mean_xp_credit_1"], 2)
        self.assertAlmostEqual(baseline["arms"]["upgrade8_first"]["mean_xp_credit_1"], 58)

    def test_upgrade_cost_changes_hit_and_recovery(self):
        low = case(80, upgrade_cost_gold=40)["arms"]["upgrade8_first"]
        high = case(80, upgrade_cost_gold=72)["arms"]["upgrade8_first"]
        self.assertGreater(low["hit_rate"], high["hit_rate"])
        self.assertLess(low["mean_rounds_to_50"], high["mean_rounds_to_50"])
        self.assertLess(low["mean_interest_shortfall_5"], high["mean_interest_shortfall_5"])

    def test_analytic_hit_boundary_across_occupancy_grid(self):
        for target_held in (0, 1, 3, 5, 8):
            for other_held in (0, 13, 26, 39):
                state = occupancy_state(target_held, other_held)
                p7 = hit_probability(5, Q7[3], 10 - target_held, 130 - other_held)
                p8 = hit_probability(5, Q8[3], 10 - target_held, 130 - other_held)
                lambda7, lambda8 = -log1p(-p7), -log1p(-p8)
                threshold = 4 + 2 * ceil(28 * lambda8 / (lambda8 - lambda7))
                self.assertEqual(threshold, 88)
                self.assertLess(case(86, states=state)["difference_8_minus_7"]["hit_rate"], 0)
                self.assertGreater(case(88, states=state)["difference_8_minus_7"]["hit_rate"], 0)


if __name__ == "__main__":
    unittest.main()
