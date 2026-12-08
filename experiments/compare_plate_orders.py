import argparse
from functools import partial
from pathlib import Path
from statistics import mean

from compare_agent_seeds import EVALUATION_SEED, TRAINING_SEEDS, summarize_runs
from compare_agents import compare, train_policy
from compare_baselines import RESULTS_DIR, save_csv, summarize
from train_q_learning import EVALUATION_EPISODES, TRAINING_EPISODES, experiment_seeds


RISK_RANK = {"L": 0, "M": 1, "H": 2}


def reversed_order(risks):
    return reversed(range(len(risks)))


def order_by_risk(risks, *, highest_first=False):
    return sorted(
        range(len(risks)), key=lambda index: RISK_RANK[risks[index]], reverse=highest_first
    )


ORDERS = {
    "original": None,
    "reversed": reversed_order,
    "high_risk_first": partial(order_by_risk, highest_first=True),
    "low_risk_first": order_by_risk,
}
ORDER_LABELS = {
    "original": "Kolejnosc wyjsciowa",
    "reversed": "Odwrocona",
    "high_risk_first": "Wysokie ryzyko najpierw",
    "low_risk_first": "Niskie ryzyko najpierw",
}


def compare_orders(training_episodes, test_episodes):
    _, _, env_seed, action_seed = experiment_seeds(EVALUATION_SEED)
    runs_by_order = {order_name: [] for order_name in ORDERS}

    for seed in TRAINING_SEEDS:
        policy, _ = train_policy(training_episodes, seed, action_seed)
        records_by_order = {}
        for order_name, plate_order in ORDERS.items():
            policy.rng.seed(action_seed)
            records_by_order[order_name] = compare(
                {"Q-learning": policy}, env_seed, test_episodes, plate_order=plate_order
            )

        reference = records_by_order["original"]
        for order_name, records in records_by_order.items():
            average_change = mean(
                abs(row["reward"] - original["reward"])
                for row, original in zip(records, reference, strict=True)
            )
            runs_by_order[order_name].append({
                "plate_order": order_name,
                **summarize(records, "Q-learning"),
                "mean_absolute_reward_change": average_change,
                "training_seed": seed,
                "training_episodes": training_episodes,
                "evaluation_seed": EVALUATION_SEED,
            })

    runs = [row for order_runs in runs_by_order.values() for row in order_runs]
    summaries = [
        {
            "plate_order": order_name,
            **summarize_runs(order_runs, "Q-learning"),
            "mean_absolute_reward_change": round(
                mean(row["mean_absolute_reward_change"] for row in order_runs), 3
            ),
        }
        for order_name, order_runs in runs_by_order.items()
    ]
    return runs, summaries


def main():
    parser = argparse.ArgumentParser(description="Porownanie kolejnosci plytek podczas testu.")
    parser.add_argument("--episodes", type=int, default=TRAINING_EPISODES)
    parser.add_argument("--test-episodes", type=int, default=EVALUATION_EPISODES)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if args.episodes < 1 or args.test_episodes < 1:
        parser.error("--episodes i --test-episodes musza byc liczbami dodatnimi.")

    runs, summaries = compare_orders(args.episodes, args.test_episodes)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(args.output_dir / "plate_order_runs.csv", runs)
    save_csv(args.output_dir / "plate_order_summary.csv", summaries)

    print(f"Trening: {len(TRAINING_SEEDS)} ziaren po {args.episodes} partii w kolejnosci wyjsciowej")
    print(f"Test: {args.test_episodes} wspolnych partii, ziarno: {EVALUATION_SEED}\n")
    print("Kolejnosc                Nagroda  Przeoczone wady  Bledne odrzucenia  Inspekcje  Zmiana |pkt|")
    for row in summaries:
        print(
            f"{ORDER_LABELS[row['plate_order']]:<24} {row['mean_reward']:+7.3f}"
            f" {row['missed_defect_rate_pct']:>15.2f}% {row['false_rejection_rate_pct']:>17.2f}%"
            f" {row['mean_inspections']:>9.3f} {row['mean_absolute_reward_change']:>12.3f}"
        )
    print(f"\nWyniki zapisano w: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
