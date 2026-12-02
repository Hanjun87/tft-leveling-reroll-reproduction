"""Cash, experience, and automatic-shop trajectory after the one-round search."""

import math


def upgrade_cost(config, xp):
    remaining = max(0, config["xp_needed_level_7_to_8"] - xp)
    return math.ceil(remaining / config["xp_purchase_size"]) * config["xp_purchase_gold"]


def interest(config, gold):
    return min(config["max_interest_assumption"], gold // config["interest_step_assumption"])


def follow_up(config, post_search_gold, level, initial_xp):
    """Track cash and passive XP while the search level stays fixed."""
    gold = post_search_gold
    interest_threshold = config["interest_step_assumption"] * config["max_interest_assumption"]
    rounds_to_50 = 0 if gold >= interest_threshold else None
    interest_gap = 0
    shop_level_history = []
    cash_history = [gold]
    interest_gap_history = [0]
    full_upgrade_cost = upgrade_cost(config, 0)
    xp_gold_rate = config["xp_purchase_gold"] / config["xp_purchase_size"]
    xp_credit = initial_xp * xp_gold_rate
    if level == 8:
        xp_credit += full_upgrade_cost
    xp_credit_history = [xp_credit]

    for t in range(config["post_hit_comparison_rounds"]):
        passive_xp = config["passive_xp_per_future_round_assumption"]
        xp_credit += passive_xp * xp_gold_rate
        shop_level_history.append(level)
        interest_gap += config["max_interest_assumption"] - interest(config, gold)
        gold += config["base_income_assumption"] + interest(config, gold)
        cash_history.append(gold)
        xp_credit_history.append(xp_credit)
        interest_gap_history.append(interest_gap)
        if rounds_to_50 is None and gold >= interest_threshold:
            rounds_to_50 = t + 1

    return {
        "rounds_to_50": rounds_to_50,
        "cash_by_round": {str(t): gold for t, gold in enumerate(cash_history) if t},
        "cash_history": cash_history,
        "interest_gap_history": interest_gap_history,
        "shop_level_history": shop_level_history,
        "xp_credit_history": xp_credit_history,
    }
