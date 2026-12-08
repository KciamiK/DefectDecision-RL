import argparse
from pathlib import Path
from statistics import mean, stdev

from compare_agents import baseline_policies, compare, train_policy
from compare_baselines import RESULTS_DIR, save_csv, summarize
from train_q_learning import EVALUATION_EPISODES, TRAINING_EPISODES, experiment_seeds


TRAINING_SEEDS = (2026, 2027, 2028, 2029, 2030)
EVALUATION_SEED = 2026
METRIC_PRECISION = {
    "mean_reward": 3,
    "accuracy_pct": 2,
    "missed_defect_rate_pct": 2,
    "false_rejection_rate_pct": 2,
    "mean_inspections": 3,
}


def run_training_trial(training_seed, training_episodes, evaluation_seed, test_episodes, **env_options):
    _, _, env_seed, action_seed = experiment_seeds(evaluation_seed)
    policy, rewards = train_policy(training_episodes, training_seed, action_seed, **env_options)
    records = compare({"Q-learning": policy}, env_seed, test_episodes, **env_options)
    result = {
        **summarize(records, "Q-learning"),
        "training_seed": training_seed,
        "training_episodes": training_episodes,
        "evaluation_seed": evaluation_seed,
    }
    return result, rewards


def summarize_runs(runs, agent_name):
    agent_runs = [row for row in runs if row["agent"] == agent_name]
    first_run = agent_runs[0]
    summary = {
        "agent": agent_name,
        "runs": len(agent_runs),
        "test_episodes": first_run["episodes"],
        "training_episodes": first_run["training_episodes"],
        "evaluation_seed": first_run["evaluation_seed"],
    }
    for metric, digits in METRIC_PRECISION.items():
        values = [row[metric] for row in agent_runs]
        summary[metric] = round(mean(values), digits)
        summary[f"{metric}_sd"] = round(stdev(values), digits) if len(values) > 1 else None
    return summary


def compare_variants(variants, variant_column, training_episodes, test_episodes):
    runs = []
    summaries = []
    for variant, env_options in variants.items():
        variant_runs = []
        for seed in TRAINING_SEEDS:
            result, _ = run_training_trial(
                seed, training_episodes, EVALUATION_SEED, test_episodes, **env_options
            )
            variant_runs.append({variant_column: variant, **result})
        runs.extend(variant_runs)
        summaries.append({
            variant_column: variant,
            **summarize_runs(variant_runs, "Q-learning"),
        })
    return runs, summaries


def main():
    parser = argparse.ArgumentParser(description="Porownanie wynikow dla wielu ziaren treningu.")
    parser.add_argument("--training-seeds", type=int, nargs="+", default=TRAINING_SEEDS)
    parser.add_argument("--evaluation-seed", type=int, default=EVALUATION_SEED)
    parser.add_argument("--episodes", type=int, default=TRAINING_EPISODES)
    parser.add_argument("--test-episodes", type=int, default=EVALUATION_EPISODES)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if args.episodes < 1 or args.test_episodes < 1:
        parser.error("--episodes i --test-episodes musza byc liczbami dodatnimi.")
    if len(args.training_seeds) < 2 or len(set(args.training_seeds)) != len(args.training_seeds):
        parser.error("Podaj co najmniej dwa rozne ziarna treningu.")
    if any(seed < 0 for seed in args.training_seeds):
        parser.error("Ziarna treningu musza byc nieujemne.")

    _, _, env_seed, action_seed = experiment_seeds(args.evaluation_seed)
    baselines = baseline_policies(action_seed)
    baseline_records = compare(baselines, env_seed, args.test_episodes)
    runs = [
        {
            **summarize(baseline_records, name),
            "training_seed": None,
            "training_episodes": None,
            "evaluation_seed": args.evaluation_seed,
        }
        for name in baselines
    ]

    training_history = []
    for training_seed in args.training_seeds:
        result, rewards = run_training_trial(
            training_seed, args.episodes, args.evaluation_seed, args.test_episodes
        )
        runs.append(result)
        training_history.extend(
            {"training_seed": training_seed, "episode": number, "reward": reward}
            for number, reward in enumerate(rewards, start=1)
        )

    summaries = [summarize_runs(runs, name) for name in (*baselines, "Q-learning")]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(args.output_dir / "agent_seed_comparison_runs.csv", runs)
    save_csv(args.output_dir / "agent_seed_comparison_summary.csv", summaries)
    save_csv(args.output_dir / "q_learning_training_rewards.csv", training_history)

    print(f"Trening Q-learningu: {args.episodes} partii na ziarno")
    print(f"Test: {args.test_episodes} wspolnych partii, ziarno: {args.evaluation_seed}\n")
    print("Agent        Ziarno   Nagroda  Skutecznosc  Przeoczone wady  Bledne odrzucenia  Inspekcje")
    for row in runs:
        seed_label = "-" if row["training_seed"] is None else str(row["training_seed"])
        print(
            f"{row['agent']:<12} {seed_label:>6} {row['mean_reward']:+9.3f}"
            f" {row['accuracy_pct']:>10.2f}% {row['missed_defect_rate_pct']:>15.2f}%"
            f" {row['false_rejection_rate_pct']:>17.2f}% {row['mean_inspections']:>9.3f}"
        )
    q_learning = summaries[-1]
    print(
        f"\nSrednia nagroda Q-learningu: {q_learning['mean_reward']:+.3f}"
        f" (odchylenie standardowe: {q_learning['mean_reward_sd']:.3f})"
    )
    print(f"Wyniki zapisano w: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
