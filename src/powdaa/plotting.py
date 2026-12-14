"""Figures for the difficulty-adjustment study.

Bands are interquartile ranges across replications. Lines are medians,
except the analytical ASERT panel, where the line is the cross-replication
mean of log(D/h) so it can be compared with the conditional-mean recursion.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from powdaa.analysis import AnalyticalResult
from powdaa.config import RULE_LABELS, RULE_ORDER

COLORS = {
    "bitcoin": "#0072B2",
    "cw144": "#D55E00",
    "asert": "#009E73",
}
HATCHES = {"bitcoin": "", "cw144": "//", "asert": ".."}
LINESTYLES = {"bitcoin": "-", "cw144": "--", "asert": "-."}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e0e0e0",
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "legend.frameon": False,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # bbox_inches keeps titles and legends that sit just above the axes.
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def _band(ax, x, median, q25, q75, name: str) -> None:
    ax.fill_between(x, q25, q75, color=COLORS[name], alpha=0.18, linewidth=0)
    ax.plot(
        x,
        median,
        color=COLORS[name],
        linestyle=LINESTYLES[name],
        linewidth=1.8,
        label=RULE_LABELS[name],
    )


def plot_step_intervals(curves: dict, tau: float, epsilon: float, out: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=False)
    titles = {
        "drop": "Hash rate drops from 1 to 1/4",
        "rise": "Hash rate rises from 1 to 4",
    }
    for ax, key in zip(axes, ("drop", "rise")):
        panel = curves[key]
        x = panel["days"]
        for name in RULE_ORDER:
            series = panel["rules"][name]
            _band(ax, x, series["median"] / 60.0, series["q25"] / 60.0, series["q75"] / 60.0, name)
        target = tau / 60.0
        ax.axhline(target, color="#222222", linewidth=0.9, label="target, 10 min")
        ax.axhspan(target * (1 - epsilon), target * (1 + epsilon), color="#222222", alpha=0.05, linewidth=0)
        ax.set_title(titles[key])
        ax.set_xlabel("Days since the hash-rate step")
        ax.set_xlim(0, x[-1] if len(x) else 1)
    axes[0].set_ylabel("144-block mean interval (minutes)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 1.08))
    fig.suptitle("Realized block interval after a step in hash rate", y=1.14)
    fig.tight_layout()
    _save(fig, out)


def plot_step_difficulty(curves: dict, out: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    specs = {
        "drop": ("Hash rate drops from 1 to 1/4", 0.25),
        "rise": ("Hash rate rises from 1 to 4", 4.0),
    }
    for ax, key in zip(axes, ("drop", "rise")):
        panel = curves[key]
        title, equilibrium = specs[key]
        x = panel["days"]
        for name in RULE_ORDER:
            series = panel["rules"][name]
            _band(ax, x, series["median"], series["q25"], series["q75"], name)
        ax.axhline(equilibrium, color="#222222", linewidth=0.9, linestyle=":", label="new equilibrium")
        ax.set_title(title)
        ax.set_xlabel("Days since the hash-rate step")
        ax.set_xlim(0, x[-1] if len(x) else 1)
    axes[0].set_ylabel("Difficulty in force")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 1.08))
    fig.suptitle("Controller state after a step in hash rate", y=1.14)
    fig.tight_layout()
    _save(fig, out)


def plot_square(panel: dict, out: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    days = panel["phase"] * panel["period_days"]
    tau = panel["tau"]
    high, low = panel["high"], panel["low"]
    ref_interval = np.where(panel["phase"] < 0.5, tau / high, tau / low) / 60.0
    ref_difficulty = np.where(panel["phase"] < 0.5, high, low)
    for name in RULE_ORDER:
        series = panel["rules"][name]
        _band(
            axes[0],
            days,
            series["interval"]["median"] / 60.0,
            series["interval"]["q25"] / 60.0,
            series["interval"]["q75"] / 60.0,
            name,
        )
        _band(
            axes[1],
            days,
            series["difficulty"]["median"],
            series["difficulty"]["q25"],
            series["difficulty"]["q75"],
            name,
        )
    axes[0].plot(days, ref_interval, color="#222222", linestyle=":", linewidth=1.2, label="fixed difficulty 1")
    axes[0].axhline(tau / 60.0, color="#666666", linewidth=0.8)
    axes[1].plot(days, ref_difficulty, color="#222222", linestyle=":", linewidth=1.2, label="hash rate")
    axes[0].set_ylabel("Mean block interval in the phase bin (minutes)")
    axes[1].set_ylabel("Mean difficulty in the phase bin")
    for ax in axes:
        ax.set_xlabel(f"Day within the {panel['period_days']:.0f}-day cycle")
        ax.set_xlim(0, panel["period_days"])
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle(
        f"One cycle of a square-wave hash rate, period {panel['period_days']:.0f} days",
        y=1.02,
    )
    fig.tight_layout()
    _save(fig, out)


def plot_constant_difficulty(panel: dict, out: Path) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = panel["days"]
    for name in RULE_ORDER:
        series = panel["rules"][name]
        _band(ax, x, series["median"], series["q25"], series["q75"], name)
    ax.axhline(1.0, color="#222222", linewidth=0.9, label="equilibrium")
    ax.set_xlabel("Days from the start of the evaluation window")
    ax.set_ylabel("Difficulty in force")
    ax.set_title("Difficulty while the hash rate stays at 1")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    _save(fig, out)


def plot_analytical(result: AnalyticalResult, out: Path) -> None:
    _style()
    fig, axes = plt.subplots(3, 1, figsize=(7.6, 9.2))

    ax = axes[0]
    x = result.asert_block
    ax.fill_between(x, result.asert_q25, result.asert_q75, color=COLORS["asert"], alpha=0.2, linewidth=0)
    ax.plot(x, result.asert_mean_y, color=COLORS["asert"], linewidth=1.8, label="mean of log(D/h)")
    ax.plot(x, result.asert_skeleton, color="#222222", linestyle="--", linewidth=1.2, label="conditional-mean recursion")
    ax.set_xlabel("Block index after the hash rate becomes 1.25")
    ax.set_ylabel("log(D / h)")
    ax.set_title("ASERT: simulated mean error against the one-step expectation")
    ax.legend(loc="best", fontsize=8)

    ax = axes[1]
    ax.hist(result.bitcoin_difficulties, bins=12, color=COLORS["bitcoin"], edgecolor="white")
    predicted = None
    for row in result.rows:
        if row["check"] == "bitcoin_difficulty":
            predicted = float(row["predicted"])
    if predicted is not None:
        ax.axvline(predicted, color="#222222", linestyle="--", linewidth=1.2, label="E[D] for an unclamped retarget")
    ax.set_xlabel("Difficulty of block 2016")
    ax.set_ylabel("Replications")
    ax.set_title("Bitcoin: first retarget when every block was mined at hash rate 1/2")
    ax.legend(loc="best", fontsize=8)

    ax = axes[2]
    for name in RULE_ORDER:
        ax.plot(
            result.cold_height,
            result.cold_median_difficulty[name],
            color=COLORS[name],
            linestyle=LINESTYLES[name],
            linewidth=1.6,
            label=RULE_LABELS[name],
        )
    ax.axhline(0.25, color="#222222", linewidth=0.9, label="equilibrium 0.25")
    ax.set_xlabel("Block height, cold start at hash rate 1/4")
    ax.set_ylabel("Median difficulty")
    ax.set_title("Cold start: median difficulty from the first block")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    _save(fig, out)


def _grouped(ax, categories, values_by_rule, errors_by_rule, ylabel: str, title: str) -> None:
    x = np.arange(len(categories))
    width = 0.24
    for i, name in enumerate(RULE_ORDER):
        offset = (i - 1) * width
        vals = np.asarray(values_by_rule[name], dtype=float)
        err = errors_by_rule[name]
        ax.bar(
            x + offset,
            vals,
            width=width,
            color=COLORS[name],
            hatch=HATCHES[name],
            edgecolor="black",
            linewidth=0.4,
            label=RULE_LABELS[name],
        )
        if err is not None:
            low, high = err
            yerr = np.vstack([vals - np.asarray(low), np.asarray(high) - vals])
            yerr = np.clip(yerr, 0, None)
            ax.errorbar(x + offset, vals, yerr=yerr, fmt="none", ecolor="black", capsize=2, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def plot_summary_rms(summary: list[dict], out: Path) -> None:
    _style()
    labels = {
        "constant": "Constant",
        "drop": "Drop to 1/4",
        "rise": "Rise to 4×",
        "square4": "Square, 4-day",
        "square16": "Square, 16-day",
    }
    order = [k for k in labels if any(row["scenario"] == k for row in summary)]
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    values = {name: [] for name in RULE_ORDER}
    low = {name: [] for name in RULE_ORDER}
    high = {name: [] for name in RULE_ORDER}
    for scenario in order:
        for name in RULE_ORDER:
            row = next(r for r in summary if r["scenario"] == scenario and r["rule"] == name)
            stat = row["rolling_rms"]
            values[name].append(stat["mean"])
            low[name].append(stat["mean"] - stat["se"])
            high[name].append(stat["mean"] + stat["se"])
    _grouped(
        ax,
        [labels[k] for k in order],
        values,
        {name: (low[name], high[name]) for name in RULE_ORDER},
        "RMS of (rolling mean / target − 1)",
        "Block-time deviation over the evaluation window",
    )
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    _save(fig, out)


def _step_metric_panel(summary, field, ylabel, title, scale):
    order = ["drop", "rise"]
    labels = ["Drop to 1/4", "Rise to 4×"]
    values = {name: [] for name in RULE_ORDER}
    low = {name: [] for name in RULE_ORDER}
    high = {name: [] for name in RULE_ORDER}
    for scenario in order:
        for name in RULE_ORDER:
            row = next(r for r in summary if r["scenario"] == scenario and r["rule"] == name)
            stat = row[field]
            median = stat["median"]
            if median is None or (isinstance(median, float) and math.isnan(median)):
                values[name].append(0.0)
                low[name].append(0.0)
                high[name].append(0.0)
            else:
                values[name].append(median * scale)
                low[name].append(stat["q25"] * scale)
                high[name].append(stat["q75"] * scale)
    return labels, values, low, high, ylabel, title


def plot_summary_recovery(summary: list[dict], out: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.0))
    panels = [
        ("recovery_seconds", 1 / 86_400.0, "Median recovery (days)", "Rolling-mean recovery"),
        ("settle_seconds", 1 / 86_400.0, "Median settling time (days)", "Difficulty inside ±20%"),
        ("overshoot", 1.0, "Median overshoot", "Overshoot past the new equilibrium"),
    ]
    for ax, (field, scale, ylabel, title) in zip(axes, panels):
        labels, values, low, high, ylabel, title = _step_metric_panel(summary, field, ylabel, title, scale)
        _grouped(
            ax,
            labels,
            values,
            {name: (low[name], high[name]) for name in RULE_ORDER},
            ylabel,
            title,
        )
    axes[0].legend(loc="best", fontsize=7)
    fig.tight_layout()
    _save(fig, out)


def plot_summary_oscillation(summary: list[dict], out: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    order = ["square4", "square16"]
    labels = ["4-day period", "16-day period"]
    values = {name: [] for name in RULE_ORDER}
    low = {name: [] for name in RULE_ORDER}
    high = {name: [] for name in RULE_ORDER}
    for scenario in order:
        for name in RULE_ORDER:
            row = next(r for r in summary if r["scenario"] == scenario and r["rule"] == name)
            stat = row["state_gap_norm"]
            values[name].append(stat["median"])
            low[name].append(stat["q25"])
            high[name].append(stat["q75"])
    _grouped(
        axes[0],
        labels,
        values,
        {name: (low[name], high[name]) for name in RULE_ORDER},
        "Normalized block-time gap",
        "Square wave: residual oscillation of block time",
    )
    axes[0].axhline(0.0, color="#222222", linewidth=0.8)
    axes[0].axhline(1.0, color="#666666", linestyle=":", linewidth=0.8)

    const_vals = []
    const_err_low = []
    const_err_high = []
    for name in RULE_ORDER:
        row = next(r for r in summary if r["scenario"] == "constant" and r["rule"] == name)
        stat = row["difficulty_cv"]
        const_vals.append(stat["median"])
        const_err_low.append(stat["q25"])
        const_err_high.append(stat["q75"])
    x = np.arange(len(RULE_ORDER))
    axes[1].bar(
        x,
        const_vals,
        color=[COLORS[name] for name in RULE_ORDER],
        hatch=[HATCHES[name] for name in RULE_ORDER],
        edgecolor="black",
        linewidth=0.4,
    )
    yerr = np.vstack(
        [
            np.asarray(const_vals) - np.asarray(const_err_low),
            np.asarray(const_err_high) - np.asarray(const_vals),
        ]
    )
    axes[1].errorbar(x, const_vals, yerr=np.clip(yerr, 0, None), fmt="none", ecolor="black", capsize=3)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([RULE_LABELS[name] for name in RULE_ORDER], rotation=15)
    axes[1].set_ylabel("Time-weighted CV of difficulty")
    axes[1].set_title("Constant hash rate: controller variation")
    axes[0].legend(loc="best", fontsize=8)
    fig.tight_layout()
    _save(fig, out)


def plot_all(bundle: dict, out_dir: Path) -> None:
    plots = out_dir / "plots"
    plot_step_intervals(bundle["step_interval"], bundle["tau"], bundle["epsilon"], plots / "step_interval.png")
    plot_step_difficulty(bundle["step_difficulty"], plots / "step_difficulty.png")
    plot_square(bundle["square"]["square4"], plots / "square_4d.png")
    plot_square(bundle["square"]["square16"], plots / "square_16d.png")
    plot_constant_difficulty(bundle["constant_difficulty"], plots / "constant_difficulty.png")
    plot_analytical(bundle["analytical"], plots / "analytical.png")
    plot_summary_rms(bundle["summary"], plots / "summary_rms.png")
    plot_summary_recovery(bundle["summary"], plots / "summary_recovery.png")
    plot_summary_oscillation(bundle["summary"], plots / "summary_oscillation.png")
