"""Build the manuscript's vector figures from archived experiment outputs."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter


ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "work" / "paper" / "figures"
EXPERIMENTS = {
    name: path for path in (ROOT / "experiments").iterdir()
    for name in ("parameter_study", "extended_analysis", "joint_probability", "deadlines")
    if path.name.endswith(f"_v01_{name}_01")
}
ARMS = ("roll_at_level7", "upgrade8_first")
STYLES = (
    {"color": "#215c8c", "marker": "o", "linestyle": "-"},
    {"color": "#9e441c", "marker": "s", "linestyle": "--"},
)
LABELS = {
    "en": ("Roll at level 7", "Level to 8 first"),
    "zh": ("七级先搜", "先升八再搜"),
}


def rows(experiment, filename):
    with (EXPERIMENTS[experiment] / filename).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def values(records, column):
    return [float(record[column]) for record in records]


def axis(ax, xlabel, ylabel, heading=None):
    if heading:
        ax.set_title(heading, loc="left", pad=6, fontweight="semibold")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y", color="#e0e0e0", linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, lang, name):
    folder = OUT / lang
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.pdf")
    plt.close(fig)


def strategy_legend(fig, handles, lang):
    fig.legend(handles, LABELS[lang], loc="upper center", ncol=2, handlelength=2.7)


def cash_paths(lang, tr):
    path = EXPERIMENTS["extended_analysis"] / "baseline_risk.json"
    risk = json.loads(path.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(6.25, 2.74), sharey=True)
    fig.subplots_adjust(left=.105, right=.974, top=.74, bottom=.20, wspace=.15)
    x = list(range(6))
    handles = []
    headings = (tr("(a) Spendable cash", "(a) 可用现金"),
                tr("(b) Cash + XP equivalent", "(b) 现金与经验等值之和"))
    for ax, key, title in zip(axes, ("cash", "asset"), headings):
        for arm, style in zip(ARMS, STYLES):
            trace = [risk[arm][key][str(t)] for t in x]
            line, = ax.plot(x, values(trace, "mean"), **style)
            if key == "cash":
                handles.append(line)
            ax.fill_between(x, values(trace, "p10"), values(trace, "p90"),
                            color=style["color"], alpha=.10, linewidth=0)
        ax.set(xticks=x, xlim=(-.12, 5.13))
        axis(ax, tr("Income settlements after search", "搜牌后的收入结算次数"), None, title)
    axes[0].set_ylabel(tr("Gold", "金币"))
    axes[0].axhline(50, color="#525252", linestyle=":", linewidth=1)
    strategy_legend(fig, handles, lang)
    save(fig, lang, "cash_paths")


def budget_response(lang, tr):
    data = rows("parameter_study", "gold_sweep.csv")
    arms = [sorted((r for r in data if r["arm"] == arm), key=lambda r: int(r["gold"])) for arm in ARMS]
    gold = values(arms[0], "gold")
    assert gold == values(arms[1], "gold")
    boundary = gold.index(88)
    fig, axes = plt.subplots(1, 2, figsize=(6.25, 2.48), layout="constrained")
    specs = (
        ("hit_rate", 100, tr("(a) Same-round acquisition", "(a) 当回合买到率"), tr("Difference (percentage points)", "差值（百分点）")),
        ("mean_cash_5", 1, tr("(b) Cash in round 5", "(b) 第五回合现金"), tr("Difference (gold)", "差值（金）")),
    )
    for ax, (key, scale, title, ylabel) in zip(axes, specs):
        delta = [scale * (b - a) for a, b in zip(values(arms[0], key), values(arms[1], key))]
        ax.axhline(0, color="#525252", linestyle=":", linewidth=1)
        ax.axvline(88, color="#a0a0a0", linestyle="--", linewidth=1)
        ax.plot(gold, delta, color="#215c8c", marker="o")
        point = delta[boundary]
        ax.scatter([88], [point], s=38, color="#215c8c", edgecolor="white", linewidth=.8, zorder=3)
        ax.annotate(f"{point:+.2f}", (88, point), xytext=(6, -14), textcoords="offset points",
                    fontsize=9, fontweight="semibold", color="#183c59",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        ax.set(xticks=gold[::2], xlim=(62, 122))
        axis(ax, tr("Starting gold", "起始金币"), ylabel, title)
    save(fig, lang, "budget_response")


def first_copy_deadline(lang, tr):
    deadlines = [r for r in rows("deadlines", "deadlines.csv") if r["reserve"] == "0"]
    fig, ax = plt.subplots(figsize=(6.25, 2.5))
    fig.subplots_adjust(left=.105, right=.975, top=.79, bottom=.21)
    handles = []
    for level, style in zip(("7", "8"), STYLES):
        series = sorted((r for r in deadlines if r["level"] == level), key=lambda r: int(r["round"]))
        line, = ax.plot(values(series, "round"), [100*v for v in values(series, "first_seen")], **style)
        handles.append(line)
    ax.set(xticks=range(6), xlim=(-.15, 5.15), ylim=(64, 83))
    ax.axvline(4, color="#777777", linestyle=":", linewidth=1, zorder=0)
    axis(ax, tr("Free shops observed", "已观察的免费商店数"),
         tr("First-copy probability (%)", "首次见牌概率（%）"))
    strategy_legend(fig, handles, lang)
    save(fig, lang, "first_copy_deadline")


def shop_probabilities(lang, tr):
    data = [r for r in rows("joint_probability", "joint_grid.csv") if int(r["gold"]) == 80]
    fig, ax = plt.subplots(figsize=(6.25, 2.42), layout="constrained")
    tilts = sorted({float(r["theta7"]) for r in data})
    ax.axhline(0, color="#525252", linestyle=":", linewidth=1)
    legend = []
    # Draw the other curves first so that the baseline stays visible.
    for tilt in sorted(tilts, key=lambda value: value == 0):
        series = sorted((r for r in data if float(r["theta7"]) == tilt), key=lambda r: float(r["theta8"]))
        baseline = tilt == 0
        line, = ax.plot(values(series, "theta8"), [100*v for v in values(series, "hit_rate")],
                        color="#215c8c" if baseline else "#8d969d", linewidth=2 if baseline else 1,
                        marker="o" if baseline else None, alpha=1 if baseline else .65)
        if baseline:
            legend.insert(0, line)
        elif not legend:
            legend.append(line)
    ax.set_xticks(tilts)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
    axis(ax, tr("Level-8 probability tilt", "八级概率倾斜参数"),
         tr("Acquisition difference (percentage points)", "买到率差值（百分点）"))
    ax.legend(legend, (tr("Level-7 baseline", "七级基准"), tr("Other level-7 tilts", "其余七级参数")),
              loc="lower right")
    save(fig, lang, "shop_probabilities")


def switching_times():
    source = ROOT / "experiments" / "2026-11-28_icga_switch" / "comparison.csv"
    with source.open(encoding="utf-8", newline="") as handle:
        data = {(r["policy"], r["metric"]): float(r["exact"]) for r in csv.DictReader(handle)}
    ks = sorted(int(policy[6:]) for policy, metric in data if policy.startswith("switch") and metric == "buy")
    reference_x = ks[-1] + 2.5
    fig, axes = plt.subplots(1, 2, figsize=(6.25, 2.85), layout="constrained")
    for ax, specs, scale, ylabel, title in (
        (axes[0], (("buy", "Buy this round"), ("joint5", "Buy and recover")), 100,
         "Probability (%)", "(a) Purchase and recovery"),
        (axes[1], (("cash_5", "Cash"), ("asset_5", "Cash + XP")), 1,
         "Gold equivalent", "(b) Mean balance in round 5"),
    ):
        for (metric, label), style in zip(specs, STYLES):
            ax.plot(ks, [scale*data[f"switch{k}", metric] for k in ks], label=label, **style)
            ax.plot(reference_x, scale*data["stay7", metric], marker=style["marker"],
                    markerfacecolor="white", markeredgecolor=style["color"], linestyle="none")
        ax.axvline(ks[-1]+1.2, color="0.72", linewidth=.7)
        ticks = ks[::2]
        ax.set_xticks([*ticks, reference_x], [*(str(k) for k in ticks), "Stay 7"])
        ax.set_xlim(-.5, reference_x+.9)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.04), ncol=2, fontsize=7.8,
                  handlelength=1.7, columnspacing=.8)
        axis(ax, "Paid rolls before leveling", ylabel, title)
    axes[0].set_ylim(0, 89)
    axes[1].set_ylim(30, 125)
    axes[0].annotate("10.21%", (3, 100*data["switch3", "joint5"]), xytext=(10, -3),
                     textcoords="offset points", fontsize=8, va="top")
    save(fig, "en", "switching_times")


def main():
    for lang in LABELS:
        def tr(en, zh):
            return en if lang == "en" else zh

        with plt.rc_context({
            "font.family": "DejaVu Sans" if lang == "en" else "Microsoft YaHei",
            "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
            "axes.linewidth": .7, "axes.unicode_minus": False, "legend.frameon": False,
            "legend.fontsize": 9, "axes.titlesize": 10,
            "lines.linewidth": 1.7, "lines.markersize": 3.6, "pdf.fonttype": 42,
        }):
            for plot in (cash_paths, budget_response, first_copy_deadline, shop_probabilities):
                plot(lang, tr)
            if lang == "en":
                switching_times()


if __name__ == "__main__":
    main()

