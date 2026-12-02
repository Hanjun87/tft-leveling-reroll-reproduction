"""Decision deadlines, cash reserves, and within-shop sampling comparisons."""

import csv
import math
from pathlib import Path

from follow_up import interest, upgrade_cost
from run_parameter_study import BASE, Q7, Q8, occupancy_state, one_shop_hit, path


OUT = Path(__file__).resolve().parent / "experiments" / "2026-11-27_v01_deadlines_01"
GOLD = BASE["starting_gold"]
UPGRADE = upgrade_cost(BASE, BASE["initial_level_7_xp"])
ROLL = BASE["refresh_cost"]
PRICE = BASE["target_purchase_cost"]


def write_csv(name, records):
    with (OUT / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def recovery_cash_floors():
    """Work backward from full interest using the same income rule as follow_up."""
    step = BASE["interest_step_assumption"]
    threshold = step * BASE["max_interest_assumption"]
    base_income = BASE["base_income_assumption"]
    floors = [threshold]
    for _ in range(BASE["analysis_rounds"]):
        next_floor = floors[-1]
        floors.append(next(cash for cash in range(next_floor + 1)
                           if cash + base_income + interest(BASE, cash) >= next_floor))
    return floors


def deadline_rows():
    s, b, _ = occupancy_state()[0]
    records = []
    recovery_floors = recovery_cash_floors()
    for level, cost, odds in [(7, 0, Q7), (8, UPGRADE, Q8)]:
        p = one_shop_hit(odds[3], s, b)
        for reserve in (0, 10, recovery_floors[-1]):
            attempts = max(0, (GOLD - cost - PRICE - reserve) // ROLL)
            successful = [(p * (1-p)**(r-1), path(GOLD, level, r, True, UPGRADE))
                          for r in range(1, attempts + 1)]
            for t, floor in enumerate(recovery_floors):
                qualifying = max(0, min(attempts, (GOLD - cost - PRICE - floor) // ROLL))
                joint = 1 - (1-p)**qualifying
                enumerated = sum(weight for weight, state in successful if state["rounds_to_50"] <= t)
                if not math.isclose(joint, enumerated, abs_tol=1e-12):
                    raise ValueError("Cash cutoff does not match the stopping-path calculation")
                records.append(dict(level=level, reserve=reserve, attempts=attempts, round=t,
                                    first_seen=1-(1-p)**(attempts+t), bought_and_recovered=joint,
                                    minimum_recovery_cash=floor, qualifying_attempts=qualifying))
    return records


def pool_rows():
    rows = []
    for a in (0, 1, 3, 5, 8):
        for b in (0, 13, 26, 39):
            s, others, _ = occupancy_state(a, b)[0]
            for sampling in ("without_replacement", "with_replacement"):
                if sampling == "without_replacement":
                    p7, p8 = (one_shop_hit(q[3], s, others) for q in (Q7, Q8))
                else:
                    p7, p8 = (1-(1-q[3]*s/(s+others))**BASE["shop_size"] for q in (Q7, Q8))
                l7, l8 = -math.log1p(-p7), -math.log1p(-p8)
                threshold = PRICE + ROLL * math.ceil((UPGRADE // ROLL)*l8/(l8-l7))
                rows.append(dict(target_held=a, other_held=b, sampling=sampling,
                                 hit7=1-(1-p7)**((GOLD-PRICE)//ROLL),
                                 hit8=1-(1-p8)**((GOLD-UPGRADE-PRICE)//ROLL),
                                 threshold=threshold))
    return rows


def odds_tie(gold):
    s, b, _ = occupancy_state()[0]
    m7, m8 = (gold-PRICE)//ROLL, (gold-UPGRADE-PRICE)//ROLL
    target_miss = (1-one_shop_hit(Q7[3], s, b))**m7
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo+hi)/2
        if (1-one_shop_hit(mid, s, b))**m8 > target_miss:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv("deadlines.csv", deadline_rows())
    write_csv("pool_comparison.csv", pool_rows())
    write_csv("local_threshold.csv", [dict(gold=88, level8_four_cost_tie=odds_tie(88))])
