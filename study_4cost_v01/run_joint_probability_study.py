"""Joint gold and both full shop-odds vectors: exact three-outcome regime analysis."""

import csv
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from run_parameter_study import Q7, Q8, case, evaluate, one_shop_hit, occupancy_state, tilt


HERE = Path(__file__).resolve().parent
RUN_ID = "2026-11-26_v01_joint_probability_01"
OUT = HERE / "experiments" / RUN_ID
FIG = OUT / "figures"
GOLDS = list(range(64, 121, 4))
THETAS = [round(i / 10, 1) for i in range(-3, 4)]
METRICS = ("hit_rate", "mean_asset_5", "mean_tier_5", "prob_target_seen_by_5", "mean_cash_5")


def regime(d):
    """Compare acquisition, resource progress, mean tier, and target visibility."""
    signs = [d[k] for k in METRICS[:4]]
    if all(x > 1e-10 for x in signs):
        return "eight_dominates"
    if all(x < -1e-10 for x in signs):
        return "seven_dominates"
    return "tradeoff"


def horizon_regime(d, t):
    signs = (d["hit_rate"], d[f"mean_asset_{t}"], d[f"mean_tier_{t}"],
             d[f"prob_target_seen_by_{t}"])
    if all(x > 1e-10 for x in signs):
        return "eight_dominates"
    if all(x < -1e-10 for x in signs):
        return "seven_dominates"
    return "tradeoff"


def expected_hit(gold, q4, level, states):
    max_rolls = (gold - (56 if level == 8 else 0) - 4) // 2
    if max_rolls <= 0:
        return 0.0
    return sum(mass * (1 - (1 - one_shop_hit(q4, s, b)) ** max_rolls)
               for s, b, mass in states)


def thresholds(states):
    result = []
    for theta7 in THETAS:
        q7 = tilt(Q7, theta7)
        for theta8 in THETAS:
            q8 = tilt(Q8, theta8)
            first = next((gold for gold in range(62, 161, 2)
                          if expected_hit(gold, q8[3], 8, states)
                          >= expected_hit(gold, q7[3], 7, states)), None)
            result.append({"theta7": theta7, "theta8": theta8,
                           "q7_four_cost": q7[3], "q8_four_cost": q8[3],
                           "first_gold_eight_hit_advantage": first})
    return result


def style():
    plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 220})


def save(name):
    plt.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    plt.close()


def plot_outcomes(cases):
    style()
    lookup = {(r["gold"], r["theta7"], r["theta8"]): r for r in cases}
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 3.8))
    specifications = [("hit_rate", "买到率差（百分点）", 100),
                      ("mean_asset_5", "第5次收入后进度调整资产差（金）", 1),
                      ("mean_tier_5", "5次自动刷新平均费用档差", 1),
                      ("prob_target_seen_by_5", "5次内目标出现概率差（百分点）", 100)]
    for ax, (key, title, factor) in zip(axes, specifications):
        for i, theta7 in enumerate(THETAS):
            color = "#222222" if theta7 == 0 else plt.get_cmap("viridis")(i / 6)
            ax.plot(THETAS, [lookup[(80, theta7, theta8)][key] * factor
                             for theta8 in THETAS], marker="o", ms=3,
                    lw=2.4 if theta7 == 0 else 1.2,
                    alpha=1 if theta7 == 0 else .73,
                    color=color, label=f"七级参数{theta7:+.1f}")
        ax.axhline(0, color="#999999", ls="--", lw=.9)
        ax.set(xlabel="八级完整概率倾斜参数", ylabel=title,
               xticks=THETAS)
        ax.grid(alpha=.16)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(.5, -.055), fontsize=8)
    fig.suptitle("80金：七八级概率同时变化，先升八减七级先搜", y=1.04)
    fig.tight_layout(rect=(0, .11, 1, 1))
    save("fig11_both_odds_four_outcomes")


def plot_regime_slices(cases):
    style()
    import numpy as np

    lookup = {(r["gold"], r["theta7"], r["theta8"]): r["regime"] for r in cases}
    categories = {"seven_dominates": 0, "tradeoff": 1, "eight_dominates": 2}
    colors = ["#2A9D8F", "#D7D7D7", "#E76F51"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, gold in zip(axes.flat, (64, 80, 96, 120)):
        z = np.array([[categories[lookup[(gold, t7, t8)]] for t8 in THETAS]
                      for t7 in THETAS])
        ax.imshow(z, origin="lower", interpolation="nearest",
                  cmap=ListedColormap(colors), vmin=-.5, vmax=2.5)
        ax.set(xticks=range(7), xticklabels=[f"{t:+.1f}" for t in THETAS],
               yticks=range(7), yticklabels=[f"{t:+.1f}" for t in THETAS],
               xlabel="八级概率倾斜参数", ylabel="七级概率倾斜参数",
               title=f"起始 {gold} 金")
        ax.set_xticks(np.arange(-.5, 7, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 7, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)
    fig.legend(handles=[Patch(facecolor=color, label=label) for color, label in zip(
        colors, ("七级四项均高", "存在取舍", "八级四项均高"))],
        loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, .015))
    fig.suptitle("四项指标的条件性优势；每格仅代表一个计算组合", y=.99)
    fig.tight_layout(rect=(0, .045, 1, .96))
    save("fig12_joint_strategy_regimes")


def plot_thresholds(rows):
    style()
    lookup = {(r["theta7"], r["theta8"]): r["first_gold_eight_hit_advantage"] for r in rows}
    fig, ax = plt.subplots(figsize=(7.8, 4.7))
    for i, theta7 in enumerate(THETAS):
        color = "#222222" if theta7 == 0 else plt.get_cmap("viridis")(i / 6)
        ys = [lookup[(theta7, theta8)] for theta8 in THETAS]
        ax.plot(THETAS, ys, marker="o", ms=4, lw=2.4 if theta7 == 0 else 1.3,
                alpha=1 if theta7 == 0 else .78, color=color,
                label=f"七级参数{theta7:+.1f}")
        missing = [theta8 for theta8, y in zip(THETAS, ys) if y is None]
        if missing:
            ax.scatter(missing, [160] * len(missing), marker="^", s=35,
                       edgecolor=color, facecolor="none", zorder=3)
    ax.axhline(80, color="#E76F51", ls="--", lw=.9)
    ax.set(xlabel="八级完整概率倾斜参数",
           ylabel="先升八买到率首次占优的起始金币",
           title="命中率优势边界：空心三角表示超过扫描上限160金",
           xticks=THETAS, ylim=(60, 165))
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(alpha=.18)
    fig.tight_layout()
    save("fig13_joint_odds_gold_threshold")


def write_csv(filename, rows):
    with (OUT / filename).open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pool_odds_grid():
    for gold, held_target, held_other, theta7, theta8 in product(
        (80, 88), (0, 1, 3, 5, 8), (0, 13, 26, 39), THETAS, THETAS
    ):
        states = occupancy_state(held_target, held_other)
        result = case(gold, theta7, theta8, states)
        yield {
            "gold": gold, "upgrade_cost_gold": result["upgrade_cost_gold"],
            "target_held": held_target, "other_held": held_other,
            "theta7": theta7, "theta8": theta8,
            "q7_four_cost": result["q7"][3], "q8_four_cost": result["q8"][3],
            **{key: result["difference_8_minus_7"][key] for key in METRICS},
        }


def pool_odds_local_scan():
    """Vary only the level-eight four-cost probability around the reversal."""
    states = occupancy_state(0, 39)
    baseline = case(80, 0.3, -0.3, states)
    q7, reference_q8 = baseline["q7"], baseline["q8"]
    cost = baseline["upgrade_cost_gold"]
    start = reference_q8[3]
    end = tilt(Q8, -0.2)[3]

    def contrast(gold, four_cost_probability):
        scale = (1 - four_cost_probability) / (1 - start)
        q8 = tuple(four_cost_probability if tier == 4 else probability * scale
                   for tier, probability in enumerate(reference_q8, 1))
        arms = evaluate(gold, q7, q8, states, cost)
        seven, eight = arms["roll_at_level7"], arms["upgrade8_first"]
        return {metric: eight[metric] - seven[metric] for metric in METRICS}

    for gold in (80, 88):
        lower, upper = start, end
        if not contrast(gold, lower)["mean_asset_5"] < 0 < contrast(gold, upper)["mean_asset_5"]:
            raise ValueError(f"The tested probability interval does not bracket a break-even at {gold} gold")
        for _ in range(36):
            mid = (lower + upper) / 2
            if contrast(gold, mid)["mean_asset_5"] < 0:
                lower = mid
            else:
                upper = mid

        points = sorted([
            (start, "reversal_input"), (0.21, "sample"), (0.22, "sample"),
            (0.23, "sample"), (end, "next_original_grid_probability"),
            ((lower + upper) / 2, "break_even"),
        ])
        for prob, point in points:
            yield {
                "gold": gold, "upgrade_cost_gold": cost,
                "target_held": 0, "other_held": 39, "q7_four_cost": q7[3],
                "q8_four_cost": prob, "point": point, **contrast(gold, prob),
            }


def main(plots_only=False):
    FIG.mkdir(parents=True, exist_ok=True)
    if plots_only:
        with (OUT / "joint_grid.csv").open(encoding="utf-8-sig") as fh:
            cases = [{key: int(row[key]) if key == "gold" else
                      float(row[key]) if key in ("theta7", "theta8", *METRICS) else row[key]
                      for key in row} for row in csv.DictReader(fh)]
        with (OUT / "joint_hit_thresholds.csv").open(encoding="utf-8-sig") as fh:
            boundary = [{key: float(row[key]) if key in ("theta7", "theta8", "q7_four_cost", "q8_four_cost")
                         else int(row[key]) if row[key] else None for key in row}
                        for row in csv.DictReader(fh)]
        plot_outcomes(cases)
        plot_regime_slices(cases)
        plot_thresholds(boundary)
        print(FIG)
        return
    states = occupancy_state()
    cases = []
    for gold in GOLDS:
        for theta7 in THETAS:
            for theta8 in THETAS:
                result = case(gold, theta7, theta8, states)
                d = result["difference_8_minus_7"]
                cases.append({"gold": gold, "theta7": theta7, "theta8": theta8,
                              **{key: d[key] for key in METRICS},
                              "regime": regime(d),
                              **{f"regime_t{t}": horizon_regime(d, t) for t in range(1, 6)}})
    boundary = thresholds(states)
    write_csv("joint_grid.csv", cases)
    write_csv("joint_hit_thresholds.csv", boundary)
    write_csv("pool_odds_grid.csv", list(pool_odds_grid()))
    write_csv("pool_odds_local_scan.csv", list(pool_odds_local_scan()))
    counts_by_gold = {str(g): dict(Counter(r["regime"] for r in cases if r["gold"] == g))
                      for g in GOLDS}
    (OUT / "regime_counts.json").write_text(json.dumps(counts_by_gold, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    counts_by_horizon = {str(t): {str(g): dict(Counter(r[f"regime_t{t}"] for r in cases if r["gold"] == g))
                                   for g in GOLDS} for t in range(1, 6)}
    (OUT / "regime_counts_by_horizon.json").write_text(
        json.dumps(counts_by_horizon, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_outcomes(cases)
    plot_regime_slices(cases)
    plot_thresholds(boundary)
    print(OUT)


if __name__ == "__main__":
    main("--plots-only" in sys.argv)
