import argparse
from pathlib import Path

from compare_agent_seeds import EVALUATION_SEED, TRAINING_SEEDS, run_training_trial, summarize_runs
from compare_baselines import RESULTS_DIR, save_csv
from train_q_learning import EVALUATION_EPISODES, TRAINING_EPISODES

from quality_env import RewardConfig


PENALTIES = (RewardConfig().accept_defective, -20, -30)


def main():
    parser = argparse.ArgumentParser(description="Porownanie kar za przepuszczenie wady.")
    parser.add_argument("--episodes", type=int, default=TRAINING_EPISODES)
    parser.add_argument("--test-episodes", type=int, default=EVALUATION_EPISODES)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if args.episodes < 1 or args.test_episodes < 1:
        parser.error("--episodes i --test-episodes musza byc liczbami dodatnimi.")

    runs = []
    summaries = []
    for penalty in PENALTIES:
        rewards = RewardConfig(accept_defective=penalty)
        variant_runs = []
        for seed in TRAINING_SEEDS:
            result, _ = run_training_trial(
                seed, args.episodes, EVALUATION_SEED, args.test_episodes, rewards=rewards
            )
            variant_runs.append({"accept_defective_penalty": penalty, **result})
        runs.extend(variant_runs)
        summaries.append({
            "accept_defective_penalty": penalty,
            **summarize_runs(variant_runs, "Q-learning"),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(args.output_dir / "reward_penalty_runs.csv", runs)
    save_csv(args.output_dir / "reward_penalty_summary.csv", summaries)

    print(f"Trening: {len(TRAINING_SEEDS)} ziaren po {args.episodes} partii dla kazdej kary")
    print(f"Test: {args.test_episodes} wspolnych partii, ziarno: {EVALUATION_SEED}\n")
    print("Kara  Skutecznosc  Przeoczone wady  Bledne odrzucenia  Inspekcje na partie")
    for row in summaries:
        print(
            f"{row['accept_defective_penalty']:>4} {row['accuracy_pct']:>11.2f}%"
            f" {row['missed_defect_rate_pct']:>15.2f}% {row['false_rejection_rate_pct']:>17.2f}%"
            f" {row['mean_inspections']:>19.3f}"
        )
    print(f"\nWyniki zapisano w: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
