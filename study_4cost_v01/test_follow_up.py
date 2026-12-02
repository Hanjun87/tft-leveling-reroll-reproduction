"""Checks the five-round cash and experience trajectory used by the paper."""

import json
import unittest
from pathlib import Path

from follow_up import follow_up, upgrade_cost


CONFIG = json.loads((Path(__file__).parent / "baseline_config.json").read_text(encoding="utf-8"))


class FollowUpTest(unittest.TestCase):
    def test_upgrade_cost_uses_current_xp(self):
        self.assertEqual(upgrade_cost(CONFIG, 0), 56)
        self.assertEqual(upgrade_cost(CONFIG, 16), 40)

    def test_first_future_round_adds_xp_and_automatic_shop(self):
        result = follow_up(CONFIG, 4, 8, 0)
        self.assertEqual(result["xp_credit_history"][1], 58)
        self.assertEqual(result["shop_level_history"][:5], [8] * 5)
        self.assertEqual(result["cash_by_round"]["1"], 9)
        self.assertEqual(result["rounds_to_50"], 7)

    def test_level_seven_stays_level_seven_with_enough_cash_to_upgrade(self):
        result = follow_up(CONFIG, 120, 7, 0)
        self.assertEqual(result["shop_level_history"], [7] * CONFIG["post_hit_comparison_rounds"])
        self.assertEqual(result["xp_credit_history"][:6], [0, 2, 4, 6, 8, 10])
        self.assertEqual(result["cash_by_round"]["5"], 170)


if __name__ == "__main__":
    unittest.main()
