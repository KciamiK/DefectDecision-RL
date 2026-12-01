import argparse
import csv
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
WINDOW_SIZE = 100
TEXT_COLOR = "#172b3b"
SECONDARY_TEXT = "#4e6473"
GRID_COLOR = "#dbe5ea"
Q_COLOR = "#116b65"
AGENTS = (
    ("Q-learning", "Q-learning", Q_COLOR),
    ("Heuristic", "Heurystyka", "#bd632b"),
    ("Random", "Agent losowy", "#899ca7"),
)
ERROR_METRICS = (
    ("missed_defect_rate_pct", "Przepuszczone wadliwe"),
    ("false_rejection_rate_pct", "Odrzucone poprawne"),
)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def learning_curves(rows):
    histories = defaultdict(list)
    for row in rows:
        histories[int(row["training_seed"])].append((int(row["episode"]), int(row["reward"])))
    if not histories:
        raise ValueError("Brak zapisanych epizodów treningowych.")

    episode_count = max(map(len, histories.values()))
    expected_episodes = list(range(1, episode_count + 1))
    starts = list(range(0, episode_count, WINDOW_SIZE))
    ends = [min(start + WINDOW_SIZE, episode_count) for start in starts]
    curves = []
    for seed, history in sorted(histories.items()):
        episodes, rewards = zip(*sorted(history))
        if list(episodes) != expected_episodes:
            raise ValueError(f"Niekompletna lub powtórzona numeracja epizodów dla ziarna {seed}.")
        curves.append([mean(rewards[start:end]) for start, end in zip(starts, ends)])

    return ends, curves


def plot_learning(rows, path):
    episodes, curves = learning_curves(rows)
    average = [mean(values) for values in zip(*curves)]
    fig, axis = plt.subplots(figsize=(8.6, 4.7))
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.16, top=0.77)
    fig.text(0.13, 0.91, "Przebieg uczenia Q-learningu", fontsize=18, weight="bold")
    fig.text(
        0.13, 0.84, f"Średnia nagroda w kolejnych blokach do {WINDOW_SIZE} epizodów",
        color=SECONDARY_TEXT,
    )

    for index, curve in enumerate(curves):
        axis.plot(
            episodes, curve, color="#9cb8c6", linewidth=1.2, marker=".", markersize=3,
            label="Pojedyncze treningi" if index == 0 else None,
        )
    axis.plot(
        episodes, average, color=Q_COLOR, linewidth=2.3, marker="o", markersize=3.5,
        label=f"Średnia z {len(curves)} treningów",
    )
    axis.axhline(0, color="#9daeb7", linewidth=0.9)
    axis.set_xlim(0, episodes[-1] * 1.02)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    axis.set_xlabel("Epizod treningowy (koniec bloku)")
    axis.set_ylabel("Średnia nagroda na partię [pkt]")
    axis.grid(axis="y", color=GRID_COLOR)
    axis.legend(loc="lower right", frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_errors(rows, path):
    results = {row["agent"]: row for row in rows}
    highest_rate = max(
        float(results[agent][metric]) + float(results[agent][f"{metric}_sd"] or 0)
        for agent, _, _ in AGENTS
        for metric, _ in ERROR_METRICS
    )
    xmax = ceil((highest_rate + 8) / 10) * 10
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(9.0, 4.15))
    fig.subplots_adjust(left=0.19, right=0.97, bottom=0.23, top=0.73, wspace=0.32)
    fig.text(0.19, 0.91, "Błędy decyzji na partiach testowych", fontsize=18, weight="bold")
    test_episodes = results["Q-learning"]["test_episodes"]
    fig.text(0.19, 0.84, f"Wspólny zestaw testowy · {test_episodes} partii", color=SECONDARY_TEXT)
    fig.text(
        0.19, 0.055, "Znaczniki przy słupkach Q-learningu pokazują ±1 odchylenie standardowe.",
        fontsize=9, color=SECONDARY_TEXT,
    )

    positions = range(len(AGENTS))
    for axis, (metric, title) in zip(axes, ERROR_METRICS):
        axis.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
        for position, (agent, _, color) in enumerate(AGENTS):
            rate = float(results[agent][metric])
            spread = results[agent][f"{metric}_sd"]
            axis.barh(position, rate, height=0.48, color=color)
            if spread:
                axis.errorbar(rate, position, xerr=float(spread), fmt="none", color=TEXT_COLOR, capsize=3)
            label = f"{rate:.2f}%".replace(".", ",")
            axis.text(rate + float(spread or 0) + xmax * 0.024, position, label, va="center", fontsize=9)
        axis.set_xlim(0, xmax)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        axis.set_xlabel("Odsetek płytek [%]")
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="x", color=GRID_COLOR)

    axes[0].set_yticks(positions, [label for _, label, _ in AGENTS])
    axes[0].invert_yaxis()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Wykresy treningu i wyników kontroli jakości.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "report" / "figures")
    args = parser.parse_args()
    learning = read_rows(args.results_dir / "q_learning_training_rewards.csv")
    errors = read_rows(args.results_dir / "agent_seed_comparison_summary.csv")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with plt.rc_context({
        "text.color": TEXT_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "axes.edgecolor": "#9daeb7",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": SECONDARY_TEXT,
        "ytick.color": SECONDARY_TEXT,
    }):
        plot_learning(learning, args.output_dir / "q_learning_curve.png")
        plot_errors(errors, args.output_dir / "agent_error_comparison.png")
    print(f"Zapisano wykresy w {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
