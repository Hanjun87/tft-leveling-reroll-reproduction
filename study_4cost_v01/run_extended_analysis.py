"""Exact risk, recovery, shop-composition, and boundary diagnostics for the paper."""

import csv
import json
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from follow_up import follow_up
from run_parameter_study import BASE, Q7, Q8, case, one_shop_hit, occupancy_state, tilt


HERE = Path(__file__).resolve().parent
RUN_ID = "2026-11-26_v01_extended_analysis_01"
OUT = HERE / "experiments" / RUN_ID
FIG = OUT / "figures"
GOLD = 80


@lru_cache(maxsize=None)
def path(level, rolls, hit):
    upgrade = 56 if level == 8 else 0
    post_cash = GOLD - upgrade - 2 * rolls - (4 if hit else 0)
    out = follow_up(BASE, post_cash, level, 0)
    return {"cash_history": out["cash_history"], "rounds_to_50": out["rounds_to_50"],
            "asset_history": [g + v for g, v in zip(out["cash_history"], out["xp_credit_history"])],
            "cash_5": out["cash_by_round"]["5"],
            "interest_shortfall": out["interest_gap_history"][5]}


def weighted_quantile(values, weights, probability):
    ordered = sorted(zip(values, weights))
    total = sum(weights)
    cumulative = 0.0
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= probability * total:
            return value
    return ordered[-1][0]


def baseline_risk(states):
    results = {}
    for level, label, q in ((7, "roll_at_level7", Q7), (8, "upgrade8_first", Q8)):
        max_rolls = (GOLD - (56 if level == 8 else 0) - 4) // 2
        paths = []
        for s, b, state_prob in states:
            p = one_shop_hit(q[3], s, b)
            survival = 1.0
            for rolls in range(1, max_rolls + 1):
                mass = state_prob * survival * p
                survival *= 1 - p
                if mass:
                    paths.append((mass, True, rolls, path(level, rolls, True)))
            if state_prob * survival:
                paths.append((state_prob * survival, False, max_rolls,
                              path(level, max_rolls, False)))
        total = sum(w for w, _, _, _ in paths)
        assert abs(total - 1) < 1e-10
        success = sum(w for w, hit, _, _ in paths if hit)
        distributions = {}
        for metric in ("cash", "asset"):
            stats = {}
            for t in range(6):
                values = [record[f"{metric}_history"][t] for _, _, _, record in paths]
                weights = [w for w, _, _, _ in paths]
                stats[str(t)] = {
                    "mean": sum(v * w for v, w in zip(values, weights)),
                    "p10": weighted_quantile(values, weights, .10),
                    "median": weighted_quantile(values, weights, .50),
                    "p90": weighted_quantile(values, weights, .90),
                }
            distributions[metric] = stats
        results[label] = {
            "success_probability": success,
            "mean_interest_shortfall": sum(w * rec["interest_shortfall"] for w, _, _, rec in paths),
            **distributions,
        }
    return results


def boundaries(states):
    rows = []
    for theta in (-.3, -.2, -.1, 0.0, .1, .2, .3):
        threshold = None
        for gold in range(62, 161, 2):
            diff = case(gold, theta8=theta, states=states)["difference_8_minus_7"]["hit_rate"]
            if diff >= 0:
                threshold = gold
                break
        rows.append({"theta8": theta, "level8_four_cost_odds": tilt(Q8, theta)[3],
                     "first_gold_with_level8_hit_advantage": threshold})
    return rows


def tier_counts(states):
    baseline = case(80, states=states)
    out = {}
    for label, arm in baseline["arms"].items():
        shops7, shops8 = arm["mean_shops_7"], arm["mean_shops_8"]
        out[label] = [5 * (shops7 * q7 + shops8 * q8) for q7, q8 in zip(Q7, Q8)]
        assert abs(sum(out[label]) - 25) < 1e-8
    return out


def opponent_diagnostics(_states):
    target_rows = []
    other_rows = []
    for target in (0, 1, 3, 5, 8):
        result = case(80, states=occupancy_state(target, 13))["arms"]
        target_rows.append({"target_held": target, "other_held": 13,
                            "level7_hit_rate": result["roll_at_level7"]["hit_rate"],
                            "level8_hit_rate": result["upgrade8_first"]["hit_rate"]})
    for other in (0, 13, 26, 39):
        result = case(80, states=occupancy_state(1, other))["arms"]
        other_rows.append({"target_held": 1, "other_held": other,
                           "level7_hit_rate": result["roll_at_level7"]["hit_rate"],
                           "level8_hit_rate": result["upgrade8_first"]["hit_rate"]})
    return target_rows, other_rows


def style():
    plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 220})


def save(name):
    plt.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    plt.close()


def plot_cash(risk):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    for ax, metric, title in zip(axes, ("cash", "asset"),
                                 ("可立即使用的现金", "现金＋升八进度的节省费用等值")):
        for label, name, color in (("roll_at_level7", "七级先搜", "#2A9D8F"),
                                   ("upgrade8_first", "先升八", "#E76F51")):
            data = risk[label][metric]
            xs = list(range(6))
            mean = [data[str(t)]["mean"] for t in xs]
            low = [data[str(t)]["p10"] for t in xs]
            high = [data[str(t)]["p90"] for t in xs]
            ax.plot(xs, mean, label=f"{name}：平均", color=color, lw=2)
            ax.fill_between(xs, low, high, alpha=.13, color=color)
        if metric == "cash":
            ax.axhline(50, color="#777777", ls="--", lw=1, label="50金利息门槛")
        ax.set(xlabel="搜索结束后的收入结算次数", ylabel="金币等值（金）", title=title,
               xticks=xs)
        ax.grid(alpha=.18)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("80金基准：均值及路径的第10—90百分位范围", y=1.02)
    fig.tight_layout()
    save("fig6_cash_distribution_over_time")


def plot_integrated_outcomes(states):
    style()
    names = ["七级先搜", "先升八"]
    arms = case(80, states=states)["arms"]
    a, b = arms["roll_at_level7"], arms["upgrade8_first"]
    xs = np.arange(2)
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.5))
    specs = [
        ("hit_rate", 100, "当回合买到率（%）", "当回合命中"),
        ("mean_refresh_spend", 1, "平均付费刷新支出（金）", "搜索成本"),
        ("prob_recovered_by_5", 100, "第5回合回到50金的概率（%）", "经济恢复"),
    ]
    for ax, (key, factor, ylabel, title) in zip(axes, specs):
        ax.bar(xs, [a[key] * factor, b[key] * factor], color=["#2A9D8F", "#E76F51"])
        ax.set(ylabel=ylabel, title=title, xticks=xs, xticklabels=names)
        ax.grid(axis="y", alpha=.18)
    fig.suptitle("全轨迹总体结果：搜索成功与失败均按概率计入", y=1.03)
    fig.tight_layout()
    save("fig7_failure_and_sunk_refresh")


def plot_boundary(rows):
    style()
    xs = [r["theta8"] for r in rows]
    ys = [r["first_gold_with_level8_hit_advantage"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(xs, ys, color="#264653", marker="o", lw=2)
    ax.axhline(80, color="#E76F51", ls="--", lw=1, label="80金基准")
    for r in rows:
        ax.annotate(f"四费{r['level8_four_cost_odds']:.1%}",
                    (r["theta8"], r["first_gold_with_level8_hit_advantage"]),
                    xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7)
    ax.set(xlabel="八级完整概率的高费用倾斜参数",
           ylabel="先升八买到率首次占优的起始金币",
           title="命中率优势边界随商店概率移动",
           xticks=xs, ylim=(72, 125))
    ax.legend(frameon=False)
    ax.grid(alpha=.18)
    fig.tight_layout()
    save("fig9_acquisition_boundary")


def plot_tiers(counts):
    style()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(1, 6)
    ax.bar(x - .18, counts["roll_at_level7"], width=.35,
           label="七级先搜", color="#2A9D8F")
    ax.bar(x + .18, counts["upgrade8_first"], width=.35,
           label="先升八", color="#E76F51")
    ax.set(xlabel="卡牌费用档", ylabel="前5个后续回合5次自动刷新的期望格数",
           title="80金基准：后续商店的全费用构成", xticks=x)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.18)
    fig.tight_layout()
    save("fig8_all_tier_shop_counts")


def plot_occupancy(target_rows, other_rows):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    names = (("level7_hit_rate", "七级先搜", "#2A9D8F"),
             ("level8_hit_rate", "先升八", "#E76F51"))
    xs = [r["target_held"] for r in target_rows]
    for key, name, color in names:
        axes[0].plot(xs, [100 * r[key] for r in target_rows], marker="o", label=name, color=color)
    axes[0].set(xlabel="对手持有的目标卡张数", ylabel="条件买到率（%）",
                title="目标卡被拿走：概率下降", xticks=xs)
    axes[0].legend(frameon=False)
    xs = [r["other_held"] for r in other_rows]
    for key, name, color in names:
        axes[1].plot(xs, [100 * r[key] for r in other_rows], marker=".", label=name, color=color)
    axes[1].set(xlabel="对手持有的非目标四费卡张数（目标占牌固定1张）",
                ylabel="条件买到率（%）", title="其他四费被拿走：目标占比上升")
    for ax in axes:
        ax.grid(alpha=.18)
    fig.suptitle("机制诊断：主结果仍对全部对手占牌求平均", y=1.04)
    fig.tight_layout()
    save("fig10_target_and_other_occupancy")


def write_csv(filename, rows):
    with (OUT / filename).open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    states = occupancy_state()
    risk = baseline_risk(states)
    boundary = boundaries(states)
    counts = tier_counts(states)
    target_rows, other_rows = opponent_diagnostics(states)
    (OUT / "baseline_risk.json").write_text(json.dumps(risk, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "tier_counts.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv("boundary_by_level8_odds.csv", boundary)
    write_csv("target_occupancy_diagnostic.csv", target_rows)
    write_csv("other_occupancy_diagnostic.csv", other_rows)
    plot_cash(risk)
    plot_integrated_outcomes(states)
    plot_boundary(boundary)
    plot_tiers(counts)
    plot_occupancy(target_rows, other_rows)
    print(OUT)


if __name__ == "__main__":
    main()
