import argparse
from pathlib import Path

from compare_agent_seeds import EVALUATION_SEED, TRAINING_SEEDS, compare_variants
from compare_baselines import RESULTS_DIR, save_csv
from train_q_learning import EVALUATION_EPISODES, TRAINING_EPISODES

from quality_env import DEFAULT_INSPECTION_BUDGET


BUDGETS = (0, 2, DEFAULT_INSPECTION_BUDGET, 6, 10)


def main():
    parser = argparse.ArgumentParser(description="Porownanie budzetow dodatkowych inspekcji.")
    parser.add_argument("--episodes", type=int, default=TRAINING_EPISODES)
    parser.add_argument("--test-episodes", type=int, default=EVALUATION_EPISODES)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if args.episodes < 1 or args.test_episodes < 1:
        parser.error("--episodes i --test-episodes musza byc liczbami dodatnimi.")

    variants = {budget: {"inspection_budget": budget} for budget in BUDGETS}
    runs, summaries = compare_variants(
        variants, "inspection_budget", args.episodes, args.test_episodes
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(args.output_dir / "inspection_budget_runs.csv", runs)
    save_csv(args.output_dir / "inspection_budget_summary.csv", summaries)

    print(f"Trening: {len(TRAINING_SEEDS)} ziaren po {args.episodes} partii dla kazdego budzetu")
    print(f"Test: {args.test_episodes} wspolnych partii, ziarno: {EVALUATION_SEED}\n")
    print("Limit  Nagroda  Skutecznosc  Przeoczone wady  Bledne odrzucenia  Inspekcje na partie")
    for row in summaries:
        print(
            f"{row['inspection_budget']:>5} {row['mean_reward']:+8.3f}"
            f" {row['accuracy_pct']:>10.2f}% {row['missed_defect_rate_pct']:>15.2f}%"
            f" {row['false_rejection_rate_pct']:>17.2f}% {row['mean_inspections']:>19.3f}"
        )
    print(f"\nWyniki zapisano w: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
