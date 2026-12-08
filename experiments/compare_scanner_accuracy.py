import argparse
from pathlib import Path

from compare_agent_seeds import EVALUATION_SEED, TRAINING_SEEDS, compare_variants
from compare_baselines import RESULTS_DIR, save_csv
from train_q_learning import EVALUATION_EPISODES, TRAINING_EPISODES

from detailed_scanner import DEFAULT_DETAILED_ERROR
from scanner import DEFAULT_BASIC_ERROR


BASIC_ERROR_RATES = (0.10, DEFAULT_BASIC_ERROR, 0.40)


def main():
    parser = argparse.ArgumentParser(description="Porownanie dokladnosci skanera podstawowego.")
    parser.add_argument("--episodes", type=int, default=TRAINING_EPISODES)
    parser.add_argument("--test-episodes", type=int, default=EVALUATION_EPISODES)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if args.episodes < 1 or args.test_episodes < 1:
        parser.error("--episodes i --test-episodes musza byc liczbami dodatnimi.")

    variants = {
        rate: {"basic_error": rate, "detailed_error": DEFAULT_DETAILED_ERROR}
        for rate in BASIC_ERROR_RATES
    }
    runs, summaries = compare_variants(
        variants, "basic_error", args.episodes, args.test_episodes
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(args.output_dir / "scanner_accuracy_runs.csv", runs)
    save_csv(args.output_dir / "scanner_accuracy_summary.csv", summaries)

    print(f"Trening: {len(TRAINING_SEEDS)} ziaren po {args.episodes} partii dla kazdego wariantu")
    print(f"Test: {args.test_episodes} wspolnych partii, ziarno: {EVALUATION_SEED}")
    print(f"Prawdopodobienstwo bledu skanera szczegolowego na ceche: {DEFAULT_DETAILED_ERROR:.0%}\n")
    print("Blad podstawowy  Nagroda  Skutecznosc  Przeoczone wady  Bledne odrzucenia  Inspekcje na partie")
    for row in summaries:
        print(
            f"{row['basic_error']:>15.0%} {row['mean_reward']:+8.3f}"
            f" {row['accuracy_pct']:>10.2f}% {row['missed_defect_rate_pct']:>15.2f}%"
            f" {row['false_rejection_rate_pct']:>17.2f}% {row['mean_inspections']:>19.3f}"
        )
    print(f"\nWyniki zapisano w: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
