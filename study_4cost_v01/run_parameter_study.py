"""Exact conditional strategy comparison over gold, full shop odds, and opponent pools."""

import csv
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model import hit_probability
from follow_up import follow_up, upgrade_cost


HERE = Path(__file__).resolve().parent
RUN_ID = "2026-11-26_v01_parameter_study_01"
OUT = HERE / "experiments" / RUN_ID
FIG = OUT / "figures"
BASE = json.loads((HERE / "baseline_config.json").read_text(encoding="utf-8"))
Q7 = tuple(BASE["tier_odds_level_7"])
Q8 = tuple(BASE["tier_odds_level_8"])
ANALYSIS_ROUNDS = (1, 2, 3, 4, 5)
METRICS = (
    "hit_rate", "mean_refresh_spend", "mean_failed_refresh_spend",
    "mean_upgrade_spend", "mean_post_search_cash", "mean_post_search_asset", "mean_rounds_to_50",
    *(f"mean_cash_{t}" for t in ANALYSIS_ROUNDS),
    *(f"mean_xp_credit_{t}" for t in ANALYSIS_ROUNDS),
    *(f"mean_asset_{t}" for t in ANALYSIS_ROUNDS),
    *(f"prob_recovered_by_{t}" for t in ANALYSIS_ROUNDS),
    *(f"mean_tier_{t}" for t in ANALYSIS_ROUNDS),
    *(f"prob_target_seen_by_{t}" for t in ANALYSIS_ROUNDS),
    "mean_interest_shortfall_5",
    "mean_target_shops", "mean_shops_7", "mean_shops_8",
)


def tilt(q, theta):
    """Exponential high-tier tilt preserves the full five-tier probability simplex."""
    z = [p * math.exp(theta * (tier - 3)) for tier, p in enumerate(q, 1)]
    total = sum(z)
    return tuple(v / total for v in z)


def occupancy_state(target_held=None, other_held=None):
    """Direct shared-pool occupancy: target copies and all other four-cost copies."""
    target_held = BASE["target_held"] if target_held is None else target_held
    other_held = BASE["other_held"] if other_held is None else other_held
    copies = BASE["copies_per_four_cost_champion"]
    other_copies = (BASE["four_cost_champion_types"] - 1) * copies
    if not (0 <= target_held <= copies and 0 <= other_held <= other_copies):
        raise ValueError("Occupied copies must stay within the shared pool")
    return [(copies - target_held, other_copies - other_held, 1.0)]


@lru_cache(maxsize=None)
def path(gold, level, rolls, hit, upgrade_cost_gold=56):
    upgrade = upgrade_cost_gold if level == 8 else 0
    post_cash = gold - upgrade - 2 * rolls - (4 if hit else 0)
    config = BASE if upgrade_cost_gold == 56 else {**BASE, "xp_needed_level_7_to_8": upgrade_cost_gold}
    out = follow_up(config, post_cash, level, 0)
    short_shops = out["shop_level_history"][:5]
    return {
        "post_cash": post_cash,
        "rounds_to_50": out["rounds_to_50"],
        **{f"cash_{t}": out["cash_by_round"][str(t)] for t in ANALYSIS_ROUNDS},
        **{f"xp_credit_{t}": out["xp_credit_history"][t] for t in ANALYSIS_ROUNDS},
        **{f"asset_{t}": out["cash_by_round"][str(t)] + out["xp_credit_history"][t]
           for t in ANALYSIS_ROUNDS},
        **{f"recovered_by_{t}": int(out["rounds_to_50"] <= t) for t in ANALYSIS_ROUNDS},
        "interest_shortfall_5": out["interest_gap_history"][5],
        "upgrade_spend": upgrade,
        "shops_7": short_shops.count(7),
        "shops_8": short_shops.count(8),
        "shop_levels": tuple(short_shops),
        "shops_7_by_t": {t: short_shops[:t].count(7) for t in ANALYSIS_ROUNDS},
        "shops_8_by_t": {t: short_shops[:t].count(8) for t in ANALYSIS_ROUNDS},
    }


@lru_cache(maxsize=None)
def one_shop_hit(q4, s, b):
    return 0.0 if s <= 0 else hit_probability(5, q4, s, b)


def evaluate(gold, q7, q8, states, upgrade_cost_gold=56):
    if upgrade_cost_gold < 0 or upgrade_cost_gold % 4:
        raise ValueError("Upgrade cost must be a nonnegative multiple of four")
    if gold < upgrade_cost_gold + 6:
        raise ValueError("Both strategies require upgrade, one refresh, and four gold to buy")
    qs = {7: q7, 8: q8}
    mean_tier = {level: sum(tier * p for tier, p in enumerate(qs[level], 1))
                 for level in (7, 8)}
    out = {level: {key: 0.0 for key in METRICS} for level in (7, 8)}
    for s, b, state_prob in states:
        one = {level: one_shop_hit(qs[level][3], s, b) for level in (7, 8)}
        after = {level: one_shop_hit(qs[level][3], s - 1, b) for level in (7, 8)}
        for level in (7, 8):
            max_rolls = (gold - (upgrade_cost_gold if level == 8 else 0) - 4) // 2
            p = one[level]
            survival = 1.0
            for r in range(1, max_rolls + 1):
                event = state_prob * survival * p
                survival *= 1 - p
                if event:
                    add_path(out[level], event, gold, level, r, True, mean_tier, after, upgrade_cost_gold)
            event = state_prob * survival
            if event:
                add_path(out[level], event, gold, level, max_rolls, False, mean_tier, one, upgrade_cost_gold)
    return {"roll_at_level7": out[7], "upgrade8_first": out[8]}


def add_path(dst, weight, gold, level, rolls, hit, mean_tier, target_p, upgrade_cost_gold):
    record = path(gold, level, rolls, hit, upgrade_cost_gold)
    s7, s8 = record["shops_7"], record["shops_8"]
    dst["hit_rate"] += weight * hit
    dst["mean_refresh_spend"] += weight * 2 * rolls
    dst["mean_failed_refresh_spend"] += weight * 2 * rolls * (not hit)
    dst["mean_upgrade_spend"] += weight * record["upgrade_spend"]
    dst["mean_post_search_cash"] += weight * record["post_cash"]
    dst["mean_post_search_asset"] += weight * (
        record["post_cash"] + (upgrade_cost_gold if level == 8 else 0))
    dst["mean_rounds_to_50"] += weight * record["rounds_to_50"]
    for t in ANALYSIS_ROUNDS:
        dst[f"mean_cash_{t}"] += weight * record[f"cash_{t}"]
        dst[f"mean_xp_credit_{t}"] += weight * record[f"xp_credit_{t}"]
        dst[f"mean_asset_{t}"] += weight * record[f"asset_{t}"]
        dst[f"prob_recovered_by_{t}"] += weight * record[f"recovered_by_{t}"]
        n7, n8 = record["shops_7_by_t"][t], record["shops_8_by_t"][t]
        dst[f"mean_tier_{t}"] += weight * (n7 * mean_tier[7] + n8 * mean_tier[8]) / t
        dst[f"prob_target_seen_by_{t}"] += weight * (
            1 - (1 - target_p[7]) ** n7 * (1 - target_p[8]) ** n8)
    dst["mean_interest_shortfall_5"] += weight * record["interest_shortfall_5"]
    dst["mean_target_shops"] += weight * (s7 * target_p[7] + s8 * target_p[8])
    dst["mean_shops_7"] += weight * s7
    dst["mean_shops_8"] += weight * s8


def case(gold, theta7=0.0, theta8=0.0, states=None, upgrade_cost_gold=56):
    states = states if states is not None else occupancy_state()
    q7, q8 = tilt(Q7, theta7), tilt(Q8, theta8)
    arms = evaluate(gold, q7, q8, states, upgrade_cost_gold)
    a, b = arms["roll_at_level7"], arms["upgrade8_first"]
    return {"gold": gold, "theta7": theta7, "theta8": theta8, "upgrade_cost_gold": upgrade_cost_gold,
            "q7": q7, "q8": q8, "arms": arms,
            "difference_8_minus_7": {key: b[key] - a[key] for key in METRICS}}


def styling():
    plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 220, "axes.grid": False})


def savefig(name):
    plt.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    plt.close()


def plot_odds():
    styling()
    x = np.arange(1, 6)
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.bar(x - .18, np.array(Q7) * 100, width=.35, label="七级", color="#2A9D8F")
    ax.bar(x + .18, np.array(Q8) * 100, width=.35, label="八级", color="#E76F51")
    ax.set(xlabel="卡牌费用档", ylabel="单个商店格概率（%）",
           xticks=x, title="基准设置的完整费用档概率")
    ax.legend(frameon=False)
    fig.tight_layout()
    savefig("fig1_full_shop_odds")


def plot_gold(gold_cases):
    styling()
    xs = [c["gold"] for c in gold_cases]
    keys = [("hit_rate", "当回合买到率（%）", 100),
            ("mean_cash_5", "第5次收入后现金（金）", 1),
            ("mean_asset_5", "第5次收入后现金与升八进度等值（金）", 1),
            ("mean_tier_5", "5次自动刷新每格平均费用档", 1)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (key, label, scale) in zip(axes, keys):
        for arm, title, color in (("roll_at_level7", "七级先搜", "#2A9D8F"),
                                  ("upgrade8_first", "先升八", "#E76F51")):
            ys = [c["arms"][arm][key] * scale for c in gold_cases]
            ax.plot(xs, ys, marker="o", ms=3, lw=1.7, label=title, color=color)
        ax.axvline(80, color="#777777", ls="--", lw=.8)
        ax.set(xlabel="起始金币", ylabel=label)
        ax.grid(alpha=.18)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("起始金币对命中、现金、升八进度及商店机会的影响", y=1.04)
    fig.tight_layout()
    savefig("fig2_gold_response")


def plot_gold_theta(cases, golds, thetas):
    styling()
    fields = [("hit_rate", "买到率差（百分点）", 100),
              ("mean_cash_5", "第5次收入后现金差（金）", 1),
              ("mean_asset_5", "第5次收入后进度调整资产差（金）", 1),
              ("mean_tier_5", "5次自动刷新平均费用档差", 1)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.8))
    lookup = {(c["gold"], round(c["theta8"], 2)): c for c in cases}
    for ax, (key, title, scale) in zip(axes.flat, fields):
        z = np.array([[lookup[(g, round(t, 2))]["difference_8_minus_7"][key] * scale
                       for g in golds] for t in thetas])
        span = max(abs(z.min()), abs(z.max()))
        im = ax.imshow(z, aspect="auto", origin="lower", interpolation="nearest",
                       cmap="RdBu_r", vmin=-span, vmax=span)
        xt = list(range(0, len(golds), 2))
        ax.set(xticks=xt, xticklabels=[golds[i] for i in xt],
               yticks=range(len(thetas)), yticklabels=[f"{t:+.1f}" for t in thetas],
               xlabel="起始金币", ylabel="八级概率倾斜参数", title=title)
        ax.set_xticks(np.arange(-.5, len(golds), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(thetas), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=.35, alpha=.6)
        ax.tick_params(which="minor", bottom=False, left=False)
        plt.colorbar(im, ax=ax, fraction=.045, pad=.02)
    fig.suptitle("先升八减七级先搜；每格对应一个计算点", y=1.01)
    fig.tight_layout()
    savefig("fig3_gold_probability_heatmaps")


def plot_both_thetas(cases, thetas):
    styling()
    lookup = {(round(c["theta7"], 2), round(c["theta8"], 2)): c for c in cases}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title, scale in ((axes[0], "hit_rate", "买到率差（百分点）", 100),
                                  (axes[1], "mean_tier_5", "平均费用档差", 1)):
        z = np.array([[lookup[(round(t7, 2), round(t8, 2))]["difference_8_minus_7"][key] * scale
                       for t7 in thetas] for t8 in thetas])
        span = max(abs(z.min()), abs(z.max()))
        im = ax.imshow(z, origin="lower", interpolation="nearest",
                       cmap="RdBu_r", vmin=-span, vmax=span)
        ax.set(xticks=range(len(thetas)), xticklabels=[f"{t:+.1f}" for t in thetas],
               yticks=range(len(thetas)), yticklabels=[f"{t:+.1f}" for t in thetas],
               xlabel="七级概率倾斜参数", ylabel="八级概率倾斜参数", title=title)
        ax.set_xticks(np.arange(-.5, len(thetas), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(thetas), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=.45, alpha=.7)
        ax.tick_params(which="minor", bottom=False, left=False)
        plt.colorbar(im, ax=ax, fraction=.046, pad=.02)
    fig.suptitle("80金时七八级概率交互；每格对应一个计算点", y=1.02)
    fig.tight_layout()
    savefig("fig4_two_probability_heatmaps")


def plot_opponents(cases):
    styling()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6), sharex=True)
    panels = (("roll_at_level7", "七级先搜：买到率（%）"),
              ("upgrade8_first", "先升八再搜：买到率（%）"),
              ("difference", "先升八减七级（百分点）"))
    for ax, (arm, ylabel) in zip(axes, panels):
        for other, color in ((0, "#264653"), (13, "#2A9D8F"),
                             (26, "#E76F51"), (39, "#7B61A8")):
            selected = sorted((c for c in cases if c["other_held"] == other),
                              key=lambda c: c["target_held"])
            values = [(c["difference_8_minus_7"]["hit_rate"] if arm == "difference"
                       else c["arms"][arm]["hit_rate"]) * 100 for c in selected]
            ax.plot([c["target_held"] for c in selected], values,
                    marker="o", label=f"其他四费占 {other} 张", color=color)
        if arm == "difference":
            ax.axhline(0, color="#888888", lw=.8)
        else:
            ax.set_ylim(0, 100)
        ax.set(xlabel="目标四费已被占用张数", ylabel=ylabel)
        ax.grid(alpha=.18)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("80金时两种策略对共享牌库占用的响应", y=1.04)
    fig.tight_layout()
    savefig("fig5_opponent_sensitivity")


def plot_upgrade_cost(cases):
    styling()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    panels = (("hit_rate", 100, "买到率差（百分点）"),
              ("mean_interest_shortfall_5", 1, "五回合利息缺口差（金）"),
              ("mean_rounds_to_50", 1, "平均恢复50金时间差（回合）"))
    for ax, (metric, scale, ylabel) in zip(axes, panels):
        for gold, color in ((80, "#264653"), (100, "#2A9D8F"), (120, "#E76F51")):
            selected = sorted((c for c in cases if c["gold"] == gold),
                              key=lambda c: c["upgrade_cost_gold"])
            ax.plot([c["upgrade_cost_gold"] for c in selected],
                    [c["difference_8_minus_7"][metric] * scale for c in selected],
                    marker="o", label=f"起始 {gold} 金", color=color)
        ax.axhline(0, color="#888888", lw=.8)
        ax.axvline(56, color="#888888", lw=.8, ls="--")
        ax.set(xlabel="假设升八费用（金）", ylabel=ylabel)
        ax.grid(alpha=.18)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    savefig("fig15_upgrade_cost_sensitivity")


def csv_rows(pathname, cases):
    fields = ["gold", "theta7", "theta8", "upgrade_cost_gold", "target_held", "other_held", "arm"] + list(METRICS)
    with (OUT / pathname).open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for c in cases:
            for arm, metrics in c["arms"].items():
                writer.writerow({"gold": c["gold"], "theta7": c["theta7"],
                                 "theta8": c["theta8"], "upgrade_cost_gold": c["upgrade_cost_gold"],
                                 "target_held": c.get("target_held", 1),
                                 "other_held": c.get("other_held", 13), "arm": arm, **metrics})


def main(plots_only=False):
    FIG.mkdir(parents=True, exist_ok=True)
    base_states = occupancy_state()
    golds = list(range(64, 121, 4))
    thetas = [round(v / 10, 1) for v in range(-3, 4)]
    gold_cases = [case(g, states=base_states) for g in golds]
    gold_theta_cases = [case(g, theta8=t, states=base_states) for t in thetas for g in golds]
    two_theta_cases = [case(80, theta7=t7, theta8=t8, states=base_states)
                       for t8 in thetas for t7 in thetas]
    opponent_cases = []
    for other in (0, 13, 26, 39):
        for target in (0, 1, 3, 5, 8):
            x = case(80, states=occupancy_state(target, other))
            x.update(target_held=target, other_held=other)
            opponent_cases.append(x)
    upgrade_costs = list(range(40, 73, 4))
    cost_cases = [case(gold, states=base_states, upgrade_cost_gold=cost)
                  for gold in golds for cost in upgrade_costs if gold >= cost + 6]
    baseline = case(80, states=base_states)
    if plots_only:
        plot_odds()
        plot_gold(gold_cases)
        plot_gold_theta(gold_theta_cases, golds, thetas)
        plot_both_thetas(two_theta_cases, thetas)
        plot_opponents(opponent_cases)
        plot_upgrade_cost(cost_cases)
        print(FIG)
        return
    (OUT / "config.json").write_text(json.dumps({
        "baseline_q7": Q7, "baseline_q8": Q8,
        "analysis_rounds": ANALYSIS_ROUNDS,
        "recovery_time_scan_rounds": 8,
        "gold_grid": golds, "tilt_grid": thetas,
        "tilt_formula": "q_Lc(theta) proportional to q_Lc(0) * exp(theta*(c-3))",
        "baseline_occupancy": {"target_held": 1, "other_held": 13},
        "target_held_grid": [0, 1, 3, 5, 8],
        "other_held_grid": [0, 13, 26, 39],
        "hypothetical_upgrade_cost_grid": upgrade_costs,
        "base_config": BASE,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "baseline_exact.json").write_text(json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_rows("gold_sweep.csv", gold_cases)
    csv_rows("gold_probability_grid.csv", gold_theta_cases)
    csv_rows("two_probability_grid.csv", two_theta_cases)
    csv_rows("opponent_sensitivity.csv", opponent_cases)
    csv_rows("upgrade_cost_sensitivity.csv", cost_cases)
    plot_odds()
    plot_gold(gold_cases)
    plot_gold_theta(gold_theta_cases, golds, thetas)
    plot_both_thetas(two_theta_cases, thetas)
    plot_opponents(opponent_cases)
    plot_upgrade_cost(cost_cases)
    report = {"baseline": baseline,
              "gold_cases": [{"gold": c["gold"], "difference_8_minus_7": c["difference_8_minus_7"]}
                             for c in gold_cases],
              "opponent_cases": [{"target_held": c["target_held"], "other_held": c["other_held"],
                                  "difference_8_minus_7": c["difference_8_minus_7"]}
                                 for c in opponent_cases],
              "upgrade_cost_cases": [{"gold": c["gold"], "upgrade_cost_gold": c["upgrade_cost_gold"],
                                      "difference_8_minus_7": c["difference_8_minus_7"]}
                                     for c in cost_cases]}
    (OUT / "highlights.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main("--plots-only" in sys.argv)
