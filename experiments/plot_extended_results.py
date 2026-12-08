import argparse
from math import ceil
from pathlib import Path

from plot_results import (
    GRID_COLOR,
    PLOT_STYLE,
    Q_COLOR,
    ROOT,
    SECONDARY_TEXT,
    TEXT_COLOR,
    read_rows,
)

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


MISSED_COLOR = "#ae4e25"
REJECTED_COLOR = "#285f93"
BASELINE_COLOR = "#607785"
ERROR_SERIES = (
    ("missed_defect_rate_pct", "Przepuszczone wadliwe", MISSED_COLOR, "o"),
    ("false_rejection_rate_pct", "Odrzucone poprawne", REJECTED_COLOR, "s"),
)
ORDER_LABELS = {
    "original": "Kolejność wyjściowa",
    "reversed": "Odwrócona",
    "high_risk_first": "Wysokie ryzyko najpierw",
    "low_risk_first": "Niskie ryzyko najpierw",
}


def decimal(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def decimal_tick(value, _position):
    return f"{value:g}".replace(".", ",")


def plot_sensitivity(penalties, budgets, scanner_rates, path):
    experiments = (
        (penalties, [abs(int(row["accept_defective_penalty"])) for row in penalties],
         [row["accept_defective_penalty"].replace("-", "−") for row in penalties],
         "Kara za przepuszczenie wady [pkt]"),
        (budgets, [int(row["inspection_budget"]) for row in budgets],
         [row["inspection_budget"] for row in budgets], "Budżet inspekcji na partię"),
        (scanner_rates, [float(row["basic_error"]) for row in scanner_rates],
         [f"{float(row['basic_error']):.0%}" for row in scanner_rates],
         "Błąd skanera podstawowego na cechę"),
    )
    fig, axes = plt.subplots(3, 2, sharey="col", figsize=(9.0, 7.8))
    fig.subplots_adjust(left=0.11, right=0.96, top=0.78, bottom=0.12, wspace=0.25, hspace=0.65)
    fig.text(0.11, 0.94, "Wpływ ustawień środowiska na decyzje", fontsize=18, weight="bold")

    for (error_axis, inspection_axis), (rows, levels, labels, xlabel) in zip(axes, experiments, strict=True):
        for metric, label, color, marker in ERROR_SERIES:
            error_axis.errorbar(
                levels, [float(row[metric]) for row in rows],
                yerr=[float(row[f"{metric}_sd"]) for row in rows],
                color=color, marker=marker, linewidth=1.6, capsize=3, label=label,
            )
        inspection_axis.errorbar(
            levels, [float(row["mean_inspections"]) for row in rows],
            yerr=[float(row["mean_inspections_sd"]) for row in rows],
            color=Q_COLOR, marker="o", linewidth=1.6, capsize=3,
        )
        for axis in (error_axis, inspection_axis):
            axis.margins(x=0.10)
            axis.set_xticks(levels, labels)
            axis.set_xlabel(xlabel)
            axis.grid(axis="y", color=GRID_COLOR)

    all_rows = penalties + budgets + scanner_rates
    error_limit = max(
        float(row[metric]) + float(row[f"{metric}_sd"])
        for row in all_rows for metric, _, _, _ in ERROR_SERIES
    )
    inspection_limit = max(
        float(row["mean_inspections"]) + float(row["mean_inspections_sd"]) for row in all_rows
    )
    inspection_floor = min(
        float(row["mean_inspections"]) - float(row["mean_inspections_sd"]) for row in all_rows
    )
    axes[0, 0].set_ylim(-1.2, 10 * ceil((error_limit + 3) / 10))
    axes[0, 1].set_ylim(min(-0.18, inspection_floor - 0.12), ceil(inspection_limit + 0.25))
    for axis, title in zip(axes[0], ("Błędy decyzji [%]", "Dodatkowe inspekcje na partię"), strict=True):
        axis.set_title(title, loc="left", weight="bold", fontsize=12, pad=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.105, 0.893), ncols=2, frameon=False)
    fig.text(0.11, 0.038, "Punkty oznaczają średnie z treningów, kreski pokazują ±1 odchylenie standardowe.",
             fontsize=9, color=SECONDARY_TEXT)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def reward_points(axis, rows, labels, colors, limits):
    axis.set_xlim(*limits)
    axis.set_yticks(range(len(labels)), labels)
    axis.tick_params(axis="y", length=0)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.xaxis.set_major_formatter(decimal_tick)
    axis.grid(axis="x", color=GRID_COLOR)
    label_gap = (limits[1] - limits[0]) * 0.026
    for index, (row, color) in enumerate(zip(rows, colors, strict=True)):
        value = float(row["mean_reward"])
        spread = float(row["mean_reward_sd"])
        axis.errorbar(value, index, xerr=spread, fmt="o", color=color, capsize=3, zorder=3)
        axis.text(value + spread + label_gap, index, decimal(value), va="center", fontsize=9)


def reward_limits(rows):
    lowest = min(float(row["mean_reward"]) - float(row["mean_reward_sd"]) for row in rows)
    highest = max(float(row["mean_reward"]) + float(row["mean_reward_sd"]) for row in rows)
    span = max(highest - lowest, 0.5)
    return lowest - span * 0.12, highest + span * 0.30


def plot_plate_orders(rows, path):
    labels = [ORDER_LABELS[row["plate_order"]] for row in rows]
    colors = [Q_COLOR if row["plate_order"] == "original" else BASELINE_COLOR for row in rows]
    changes = [float(row["mean_absolute_reward_change"]) for row in rows]
    fig, (reward_axis, change_axis) = plt.subplots(1, 2, sharey=True, figsize=(9.0, 3.75))
    fig.subplots_adjust(left=0.29, right=0.97, top=0.72, bottom=0.25, wspace=0.31)
    fig.text(0.10, 0.91, "Wpływ kolejności płytek", fontsize=18, weight="bold")
    fig.text(0.10, 0.11, "Kreski przy średniej nagrodzie pokazują ±1 odchylenie standardowe.",
             fontsize=9, color=SECONDARY_TEXT)
    fig.text(0.10, 0.05, "Zmiana bezwzględna porównuje wynik tej samej partii z kolejnością wyjściową.",
             fontsize=9, color=SECONDARY_TEXT)

    reward_points(reward_axis, rows, labels, colors, reward_limits(rows))
    reward_axis.set_title("Średnia nagroda [pkt]", loc="left", fontsize=11, weight="bold", pad=9)
    reward_axis.set_ylim(len(labels) - 0.5, -0.5)
    change_axis.set_title("Bezwzględna zmiana [pkt]", loc="left", fontsize=11, weight="bold", pad=9)
    limit = max(changes + [1]) * 1.24
    change_axis.set_xlim(0, limit)
    change_axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
    change_axis.xaxis.set_major_formatter(decimal_tick)
    change_axis.tick_params(axis="y", length=0)
    change_axis.grid(axis="x", color=GRID_COLOR)
    change_axis.barh(range(len(labels)), changes, height=0.42, color=colors)
    for index, value in enumerate(changes):
        change_axis.text(value + limit * 0.025, index, decimal(value), va="center", fontsize=9)

    fig.savefig(path, dpi=180)
    plt.close(fig)


def variant_label(row):
    variant = row["variant"]
    if variant == "baseline":
        return "Ustawienia bazowe"
    if variant.endswith("_episodes"):
        return f"{int(row['training_episodes']):,}".replace(",", " ") + " epizodów"
    symbol, field = {"alpha": ("α", "alpha"), "gamma": ("γ", "gamma"),
                     "epsilon": ("ε końcowe", "end_epsilon")}[variant.split("_")[0]]
    return f"{symbol} = {decimal(float(row[field]), 2)}"


def plot_hyperparameters(rows, path):
    validation = sorted(
        (row for row in rows if row["split"] == "validation"),
        key=lambda row: float(row["mean_reward"]), reverse=True,
    )
    test = [row for row in rows if row["split"] == "test"]
    selected = validation[0]["variant"]
    fig, axes = plt.subplots(
        2, 1, sharex=True, figsize=(9.0, 6.4), height_ratios=(len(validation), len(test) + 1)
    )
    fig.subplots_adjust(left=0.26, right=0.96, top=0.79, bottom=0.17, hspace=0.40)
    fig.text(0.10, 0.92, "Strojenie hiperparametrów Q-learningu", fontsize=18, weight="bold")
    fig.text(0.10, 0.046, "Kreski pokazują ±1 odchylenie standardowe między treningami.",
             fontsize=9, color=SECONDARY_TEXT)
    limits = reward_limits(validation + test)
    for axis, subset, title in zip(axes, (validation, test), ("Walidacja", "Osobny test"), strict=True):
        labels = [variant_label(row) for row in subset]
        colors = [Q_COLOR if row["variant"] == selected else BASELINE_COLOR for row in subset]
        reward_points(axis, subset, labels, colors, limits)
        axis.set_title(title, loc="left", fontsize=12, weight="bold", pad=8)
        axis.set_ylim(len(labels) - 0.5, -0.5)
    axes[-1].set_xlabel("Średnia nagroda na partię [pkt]")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Wykresy dodatkowych eksperymentów Q-learningu.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "report" / "figures")
    args = parser.parse_args()
    penalties = read_rows(args.results_dir / "reward_penalty_summary.csv")
    budgets = read_rows(args.results_dir / "inspection_budget_summary.csv")
    scanner_rates = read_rows(args.results_dir / "scanner_accuracy_summary.csv")
    plate_orders = read_rows(args.results_dir / "plate_order_summary.csv")
    hyperparameters = read_rows(args.results_dir / "hyperparameter_tuning_summary.csv")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with plt.rc_context(PLOT_STYLE):
        plot_sensitivity(penalties, budgets, scanner_rates, args.output_dir / "experiment_sensitivity.png")
        plot_plate_orders(plate_orders, args.output_dir / "plate_order_comparison.png")
        plot_hyperparameters(hyperparameters, args.output_dir / "hyperparameter_tuning_comparison.png")
    print(f"Zapisano wykresy w {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
