"""Exact stopping paths and an independent slot-level Monte Carlo check at 80 gold."""

import csv
import math
from pathlib import Path

import numpy as np

from follow_up import upgrade_cost
from run_deadline_analysis import recovery_cash_floors
from run_parameter_study import BASE, Q7, Q8, occupancy_state, one_shop_hit, path


OUT = Path(__file__).resolve().parent / "experiments" / "2026-11-28_icga_switch"
TRIALS = 2_000_000
SEED = 20261128
GOLD = BASE["starting_gold"]
COST = upgrade_cost(BASE, 0)
PRICE = BASE["target_purchase_cost"]
ROLL = BASE["refresh_cost"]
LIMIT_7 = (GOLD - PRICE) // ROLL
LIMIT_8 = (GOLD - PRICE - COST) // ROLL
TARGET, OTHER, _ = occupancy_state()[0]
P = {level: one_shop_hit(q[3], TARGET, OTHER) for level, q in [(7, Q7), (8, Q8)]}


def exact(k, gold=GOLD):
    """None stays at seven. Other policies buy XP after k misses, even at the last roll."""
    limit = (gold - PRICE - (0 if k is None else COST)) // ROLL
    early = limit if k is None else k
    if not 0 <= early <= limit:
        raise ValueError("Switch time exceeds the available roll budget")
    survival = 1.
    paths = []
    for r in range(1, limit + 1):
        level = 7 if r <= early else 8
        paths.append((survival * P[level], True, path(gold, level, r, True, COST)))
        survival *= 1 - P[level]
    miss_level = 7 if k is None else 8
    paths.append((survival, False, path(gold, miss_level, limit, False, COST)))
    values = dict(buy=1-survival)
    for t in (3, 4, 5):
        values[f"seen{t}"] = 1 - survival * (1-P[miss_level])**t
        values[f"joint{t}"] = sum(w for w, hit, state in paths if hit and state[f"cash_{t}"] >= 50)
    for metric in ("cash_5", "asset_5"):
        values[metric] = sum(w * state[metric] for w, _, state in paths)
    return values


def first_shop(rng, odds, limit, size):
    """Generate the first target shop in each sequence without using a hit probability."""
    first = np.full(size, limit + 1, dtype=np.int16)
    active = np.arange(size)
    for r in range(1, limit + 1):
        others_drawn = np.zeros(len(active), dtype=np.int16)
        hit = np.zeros(len(active), dtype=bool)
        for _ in range(BASE["shop_size"]):
            four_cost = rng.random(len(active)) < odds
            # Until the first target, every previously drawn four-cost removed a nontarget.
            draw = rng.random(len(active)) * (TARGET + OTHER - others_drawn)
            hit |= four_cost & (draw < TARGET)
            others_drawn += four_cost
        first[active[hit]] = r
        active = active[~hit]
    return first


def simulated_paths():
    """Tabulate independent trial pairs, reusing the same level streams across policies."""
    rng = np.random.default_rng(SEED)
    shape = (LIMIT_7 + 7, LIMIT_8 + 7)
    counts = np.zeros(shape, dtype=np.int64)
    for start in range(0, TRIALS, 50_000):
        size = min(50_000, TRIALS-start)
        seven = first_shop(rng, Q7[3], LIMIT_7+5, size)
        eight = first_shop(rng, Q8[3], LIMIT_8+5, size)
        counts += np.bincount(seven*shape[1]+eight, minlength=counts.size).reshape(shape)
    return counts


def simulated(k, seven, eight):
    if k is None:
        upgraded = np.zeros_like(seven, dtype=bool)
        first, limit = seven, LIMIT_7
    else:
        upgraded = seven > k
        first, limit = np.where(upgraded, k + eight, seven), LIMIT_8
    hit = first <= limit
    cash = GOLD - upgraded*COST - np.minimum(first, limit)*ROLL - hit*PRICE
    values = {"buy": hit}
    for t in range(1, 6):
        cash += BASE["base_income_assumption"] + np.minimum(
            BASE["max_interest_assumption"], cash // BASE["interest_step_assumption"])
        if t >= 3:
            values[f"seen{t}"] = first <= limit + t
            values[f"joint{t}"] = hit & (cash >= 50)
    values["cash_5"] = cash
    values["asset_5"] = cash + upgraded*BASE["xp_needed_level_7_to_8"] + 5*BASE["passive_xp_per_future_round_assumption"]
    return values


def switching_boundaries():
    floors = recovery_cash_floors()
    for gold in range(COST + PRICE + ROLL, 121):
        limit = (gold - COST - PRICE) // ROLL
        switched = [exact(k, gold) for k in range(limit + 1)]
        stayed = exact(None, gold)
        for t in (3, 4, 5):
            n7 = max(0, (gold - PRICE - floors[t]) // ROLL)
            n8 = max(0, (gold - COST - PRICE - floors[t]) // ROLL)
            joint = [row[f"joint{t}"] for row in switched]
            stay_joint = stayed[f"joint{t}"]
            for k, observed in enumerate(joint):
                early = 1 - (1-P[7])**min(k, n7)
                late = (1-P[7])**k * (1 - (1-P[8])**max(0, n8-k))
                assert math.isclose(early + late, observed, abs_tol=1e-12)
            assert math.isclose(joint[n8], min(joint), abs_tol=1e-12)
            assert max(joint) <= max(stay_joint, joint[0]) + 1e-12
            yield dict(gold=gold, rounds=t, reserve=floors[t], max_pre_upgrade_rolls=limit,
                       last_qualifying_roll_8=n8, minimum_joint=joint[n8],
                       immediate_upgrade_joint=joint[0], stay7_joint=stay_joint)


def main():
    counts = simulated_paths()
    assert counts.sum() == TRIALS
    seven, eight = np.indices(counts.shape)
    rows = []

    def record(policy, metric, reference, samples):
        mean = (counts*samples).sum()/TRIALS
        se = np.sqrt((counts*(samples-mean)**2).sum() / (TRIALS*(TRIALS-1)))
        rows.append(dict(policy=policy, metric=metric, exact=reference, simulation=mean,
                         ci_low=mean-1.96*se, ci_high=mean+1.96*se, trials=TRIALS, seed=SEED))

    for k in [None, *range(LIMIT_8+1)]:
        reference = exact(k)
        samples = simulated(k, seven, eight)
        for metric, value in reference.items():
            record("stay7" if k is None else f"switch{k}", metric, value, samples[metric])
    for t in (3, 4, 5):
        metric = f"seen{t}"
        diff = simulated(0, seven, eight)[metric].astype(int) - simulated(None, seven, eight)[metric]
        record("level8_minus_stay7", metric, exact(0)[metric]-exact(None)[metric], diff)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    boundaries = list(switching_boundaries())
    with (OUT/"boundaries.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=boundaries[0])
        writer.writeheader()
        writer.writerows(boundaries)


if __name__ == "__main__":
    main()
