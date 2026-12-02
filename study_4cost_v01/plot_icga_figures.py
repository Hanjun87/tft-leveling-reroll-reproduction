"""Draw the four ICGA figures from the archived exact results."""

import csv
from io import BytesIO
import json

from PIL import Image

from plot_paper_figures import ARMS, EXPERIMENTS, OUT, ROOT, axis, plt, rows, values


STRATEGIES = ("Roll at level 7", "Level to 8 first")
STYLES = (
    {"color": "#225e87", "marker": "o", "linestyle": "-"},
    {"color": "#963b20", "marker": "s", "linestyle": "--"},
)
SWITCH = ROOT / "experiments" / "2026-11-28_icga_switch"
DEST = OUT / "icga"


def number(ax, x, y, label, style, offset, **kwargs):
    ax.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                color=style["color"], fontsize=8.5, fontweight="semibold", **kwargs)


def cash_paths():
    source = EXPERIMENTS["extended_analysis"] / "baseline_risk.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(6.25, 2.8), sharey=True, layout="constrained")
    periods = list(range(6))
    for ax, metric, title, ylabel in zip(
        axes, ("cash", "asset"), ("(a) Spendable cash", "(b) Cash + XP"),
        ("Cash (gold)", "Gold equivalent"),
    ):
        for arm, label, style in zip(ARMS, STRATEGIES, STYLES):
            trace = [data[arm][metric][str(t)] for t in periods]
            means = values(trace, "mean")
            ax.fill_between(periods, values(trace, "p10"), values(trace, "p90"),
                            color=style["color"], alpha=.13, linewidth=0)
            ax.plot(periods, means, label=label, **style)
            number(ax, 5, means[-1], f"{means[-1]:.2f}", style, (5, 0), va="center")
        ax.set(xticks=periods, xlim=(-.18, 5.95), ylim=(0, 145))
        ax.yaxis.set_tick_params(labelleft=True)
        axis(ax, "Rounds after paid search", ylabel, title)
    axes[0].axhline(50, color="#555555", linestyle=":", linewidth=.9)
    axes[0].legend(loc="upper left", handlelength=2.4)
    return fig


def budget_response():
    points = rows("parameter_study", "gold_sweep.csv")
    stay, level = (
        {int(row["gold"]): row for row in points if row["arm"] == arm} for arm in ARMS
    )
    with (SWITCH / "boundaries.csv").open(encoding="utf-8", newline="") as handle:
        joint = {int(row["gold"]): row for row in csv.DictReader(handle) if row["rounds"] == "5"}
    budgets = sorted(stay.keys() & level.keys())
    joint_budgets = list(range(budgets[0], budgets[-1]+1, 2))
    buy = [100*(float(level[g]["hit_rate"])-float(stay[g]["hit_rate"])) for g in budgets]
    recover = [100*(float(joint[g]["immediate_upgrade_joint"])-float(joint[g]["stay7_joint"]))
               for g in joint_budgets]
    cash, assets = (
        [float(level[g][metric])-float(stay[g][metric]) for g in budgets]
        for metric in ("mean_cash_5", "mean_asset_5")
    )
    fig, axes = plt.subplots(1, 2, figsize=(6.25, 2.85), layout="constrained")
    for ax, curves, labels, ylabel, title in (
        (axes[0], ((budgets, buy), (joint_budgets, recover)), ("Buy this round", "Buy and recover"),
         "Difference (percentage points)", "(a) Purchase and recovery"),
        (axes[1], ((budgets, cash), (budgets, assets)), ("Spendable cash", "Cash + XP"),
         "Difference (gold equivalent)", "(b) Round-five balances"),
    ):
        ax.axhline(0, color="#404040", linestyle=":", linewidth=1)
        for (recorded_budgets, curve), label, style in zip(curves, labels, STYLES):
            ax.plot(recorded_budgets, curve, label=label, markevery=2, **style)
        ax.set(xticks=(64, 76, 88, 102, 112, 120), xlim=(62, 122))
        ax.legend(loc="lower right", handlelength=2.4)
        axis(ax, "Starting gold", ylabel, title)
    for budget, y, style, offset in zip(
        (88, 102), (buy[budgets.index(88)], recover[joint_budgets.index(102)]),
        STYLES, ((-4, 17), (2, -24)),
    ):
        axes[0].axvline(budget, color="#a0a0a0", linestyle=":", linewidth=.8, zorder=0)
        axes[0].plot(budget, y, marker=style["marker"], color=style["color"], zorder=4)
        number(axes[0], budget, y, f"{budget} gold", style, offset, ha="center",
               arrowprops={"arrowstyle": "-", "color": style["color"], "lw": .7})
    axes[0].set_ylim(-75, 23)
    axes[1].set_ylim(-52, 38)
    return fig


def first_copy_deadline():
    data = [row for row in rows("deadlines", "deadlines.csv") if row["reserve"] == "0"]
    fig, ax = plt.subplots(figsize=(6.25, 2.42), layout="constrained")
    lines = []
    for level, label, style in zip(("7", "8"), STRATEGIES, STYLES):
        trace = sorted((row for row in data if row["level"] == level), key=lambda row: int(row["round"]))
        prob = [100 * value for value in values(trace, "first_seen")]
        ax.plot(values(trace, "round"), prob, label=label, **style)
        lines.append(prob)
    crossover = next(t for t, (stay, level) in enumerate(zip(*lines)) if level >= stay)
    gap = lines[1][crossover] - lines[0][crossover]
    ax.axvline(crossover, color="#787878", linestyle=":", linewidth=.9, zorder=0)
    number(ax, crossover, lines[1][crossover], f"First lead: +{gap:.2f} pp",
           STYLES[1], (-2, 16), ha="center",
           arrowprops={"arrowstyle": "-", "color": STYLES[1]["color"], "lw": .7})
    ax.set(xticks=range(6), xlim=(-.18, 5.18), ylim=(64, 83))
    ax.legend(loc="upper left", handlelength=2.4)
    axis(ax, "Free shops observed", "First-copy probability (%)")
    return fig


def switching_times():
    with (SWITCH / "comparison.csv").open(encoding="utf-8", newline="") as handle:
        data = {(row["policy"], row["metric"]): float(row["exact"]) for row in csv.DictReader(handle)}
    times = sorted(int(policy.removeprefix("switch")) for policy, metric in data
                   if policy.startswith("switch") and metric == "buy")
    stay_x = times[-1] + 2.4
    fig, axes = plt.subplots(1, 2, figsize=(6.25, 2.83), layout="constrained")
    for ax, metrics, labels, scale, limits, ylabel, title in (
        (axes[0], ("buy", "joint5"), ("Buy this round", "Buy and recover"), 100, (0, 88),
         "Probability (%)", "(a) Purchase and recovery"),
        (axes[1], ("cash_5", "asset_5"), ("Spendable cash", "Cash + XP"), 1, (30, 125),
         "Gold equivalent", "(b) Round-five balances"),
    ):
        for metric, label, style in zip(metrics, labels, STYLES):
            ax.plot(times, [scale*data[f"switch{k}", metric] for k in times], label=label, **style)
            ax.plot(stay_x, scale*data["stay7", metric], marker=style["marker"],
                    markerfacecolor="white", markeredgecolor=style["color"], linestyle="none")
        ax.axvline(times[-1]+1.1, color="#aaaaaa", linewidth=.75)
        ax.set_xticks([*times, stay_x], [*(str(k) for k in times), "Stay 7"])
        ax.set(xlim=(-.5, stay_x+1), ylim=limits)
        ax.legend(loc="upper center", ncol=2, handlelength=1.8, columnspacing=.8)
        axis(ax, "Paid rolls before leveling", ylabel, title)
    minimum = min(times, key=lambda k: data[f"switch{k}", "joint5"])
    low = 100*data[f"switch{minimum}", "joint5"]
    number(axes[0], minimum, low, f"{low:.2f}%", STYLES[1], (7, -8), va="top")
    return fig


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .65,
        "axes.titlesize": 10, "axes.unicode_minus": False, "legend.frameon": False,
        "legend.fontsize": 8, "lines.linewidth": 1.55, "lines.markersize": 3.8,
        "pdf.fonttype": 42, "savefig.facecolor": "white",
    }):
        for plot in (cash_paths, budget_response, first_copy_deadline, switching_times):
            figure = plot()
            figure.savefig(DEST / f"{plot.__name__}.pdf")
            with BytesIO() as raster:
                figure.savefig(raster, format="png", dpi=600)
                with Image.open(raster) as preview:
                    preview.convert("L").save(DEST / f"{plot.__name__}.tiff",
                                              compression="tiff_lzw", dpi=(600, 600))
            plt.close(figure)


if __name__ == "__main__":
    main()
