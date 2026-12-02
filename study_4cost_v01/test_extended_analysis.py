"""Checks the risk decomposition and conditional mechanism figures."""

import unittest

from run_extended_analysis import baseline_risk, boundaries, opponent_diagnostics, tier_counts
from run_parameter_study import case, occupancy_state


class ExtendedAnalysisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states = occupancy_state()

    def test_risk_paths_reconstruct_all_path_means(self):
        baseline = case(80, states=self.states)
        risk = baseline_risk(self.states)
        for label in baseline["arms"]:
            self.assertAlmostEqual(risk[label]["success_probability"],
                                   baseline["arms"][label]["hit_rate"])
            self.assertAlmostEqual(risk[label]["cash"]["5"]["mean"],
                                   baseline["arms"][label]["mean_cash_5"])
            self.assertAlmostEqual(risk[label]["asset"]["5"]["mean"],
                                   baseline["arms"][label]["mean_asset_5"])
            self.assertLessEqual(risk[label]["cash"]["5"]["p10"],
                                 risk[label]["cash"]["5"]["median"])
            self.assertLessEqual(risk[label]["cash"]["5"]["median"],
                                 risk[label]["cash"]["5"]["p90"])

    def test_threshold_and_shop_slot_totals(self):
        thresholds = [r["first_gold_with_level8_hit_advantage"] for r in boundaries(self.states)]
        self.assertEqual(thresholds, [116, 102, 94, 88, 84, 82, 80])
        for counts in tier_counts(self.states).values():
            self.assertAlmostEqual(sum(counts), 25)

    def test_target_and_other_occupancy_directions(self):
        target, other = opponent_diagnostics(self.states)
        self.assertGreater(target[0]["level7_hit_rate"], target[-1]["level7_hit_rate"])
        self.assertLess(other[0]["level7_hit_rate"], other[-1]["level7_hit_rate"])


if __name__ == "__main__":
    unittest.main()
