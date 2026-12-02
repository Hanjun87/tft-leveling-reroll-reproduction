"""Checks joint-odds boundaries and four-outcome dominance labels."""

import unittest

from run_joint_probability_study import expected_hit, pool_odds_local_scan, regime, thresholds
from run_parameter_study import Q7, Q8, case, occupancy_state


class JointProbabilityStudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states = occupancy_state()

    def test_hit_formula_matches_full_case(self):
        result = case(80, states=self.states)
        self.assertAlmostEqual(expected_hit(80, Q7[3], 7, self.states),
                               result["arms"]["roll_at_level7"]["hit_rate"])
        self.assertAlmostEqual(expected_hit(80, Q8[3], 8, self.states),
                               result["arms"]["upgrade8_first"]["hit_rate"])

    def test_baseline_and_joint_probability_boundaries(self):
        rows = thresholds(self.states)
        lookup = {(r["theta7"], r["theta8"]): r["first_gold_eight_hit_advantage"]
                  for r in rows}
        self.assertEqual(lookup[(0.0, 0.0)], 88)
        self.assertEqual(lookup[(-0.3, -0.2)], 80)
        self.assertIsNone(lookup[(0.3, -0.3)])

    def test_dominance_and_tradeoff_examples(self):
        self.assertEqual(regime(case(80, -0.3, -0.2, self.states)["difference_8_minus_7"]),
                         "eight_dominates")
        self.assertEqual(regime(case(80, 0.0, 0.0, self.states)["difference_8_minus_7"]),
                         "tradeoff")
        self.assertEqual(regime(case(80, 0.3, -0.3, self.states)["difference_8_minus_7"]),
                         "tradeoff")

    def test_holdings_and_odds_jointly_reverse_combined_balance(self):
        concentrated = occupancy_state(0, 39)
        self.assertGreater(case(80, 0.3, -0.3, self.states)["difference_8_minus_7"]["mean_asset_5"], 0)
        self.assertGreater(case(80, states=concentrated)["difference_8_minus_7"]["mean_asset_5"], 0)
        for gold in (80, 88):
            difference = case(gold, 0.3, -0.3, concentrated)["difference_8_minus_7"]
            self.assertLess(difference["mean_asset_5"], 0)
            self.assertGreater(difference["prob_target_seen_by_5"], 0)

    def test_local_pool_odds_break_even(self):
        rows = list(pool_odds_local_scan())
        for gold, expected_probability in ((80, 0.23094052), (88, 0.22074648)):
            selected = [r for r in rows if r["gold"] == gold]
            threshold = next(r for r in selected if r["point"] == "break_even")
            self.assertAlmostEqual(threshold["q8_four_cost"], expected_probability, places=8)
            self.assertAlmostEqual(threshold["mean_asset_5"], 0.0, places=9)
            self.assertLess(selected[0]["mean_asset_5"], 0)
            self.assertGreater(selected[-1]["mean_asset_5"], 0)


if __name__ == "__main__":
    unittest.main()
