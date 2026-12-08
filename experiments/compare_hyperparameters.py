import argparse
from dataclasses import dataclass, replace
from pathlib import Path

from compare_agent_seeds import TRAINING_SEEDS, summarize_runs
from compare_agents import compare, train_policy
from compare_baselines import RESULTS_DIR, save_csv, summarize
from train_q_learning import END_EPSILON, EVALUATION_EPISODES, TRAINING_EPISODES, experiment_seeds

from q_learning_agent import DEFAULT_ALPHA, DEFAULT_GAMMA


VALIDATION_SEED = 3101
TEST_SEED = 3102


@dataclass(frozen=True)
class TrainingVariant:
    name: str
    episodes: int
    alpha: float = DEFAULT_ALPHA
    gamma: float = DEFAULT_GAMMA
    end_epsilon: float = END_EPSILON


def training_variants(episodes):
    baseline = TrainingVariant("baseline", episodes)
    return (
        baseline,
        replace(baseline, name="alpha_low", alpha=0.05),
        replace(baseline, name="alpha_high", alpha=0.20),
        replace(baseline, name="gamma_low", gamma=0.80),
        replace(baseline, name="gamma_high", gamma=0.99),
        replace(baseline, name="epsilon_low", end_epsilon=0.01),
        replace(baseline, name="epsilon_high", end_epsilon=0.10),
        replace(baseline, name="fewer_episodes", episodes=episodes // 4),
        replace(baseline, name="more_episodes", episodes=episodes * 5 // 2),
    )


def evaluate_variant(variant, policies, split, evaluation_seed, episodes):
    _, _, env_seed, action_seed = experiment_seeds(evaluation_seed)
    metadata = {
        "split": split,
        "variant": variant.name,
        "alpha": variant.alpha,
        "gamma": variant.gamma,
        "end_epsilon": variant.end_epsilon,
    }
    runs = []
    for seed, policy in policies.items():
        policy.rng.seed(action_seed)
        records = compare({"Q-learning": policy}, env_seed, episodes)
        runs.append({
            **metadata,
            **summarize(records, "Q-learning"),
            "training_seed": seed,
            "training_episodes": variant.episodes,
            "evaluation_seed": evaluation_seed,
        })

    return runs, {**metadata, **summarize_runs(runs, "Q-learning")}


def compare_hyperparameters(variants, evaluation_episodes):
    _, _, _, validation_action_seed = experiment_seeds(VALIDATION_SEED)
    policies_by_variant = {}
    validation_summaries = {}
    runs = []

    for variant in variants:
        policies = {}
        for seed in TRAINING_SEEDS:
            policy, _ = train_policy(
                variant.episodes, seed, validation_action_seed,
                alpha=variant.alpha, gamma=variant.gamma, end_epsilon=variant.end_epsilon,
            )
            policies[seed] = policy
        policies_by_variant[variant] = policies
        variant_runs, summary = evaluate_variant(
            variant, policies, "validation", VALIDATION_SEED, evaluation_episodes
        )
        runs.extend(variant_runs)
        validation_summaries[variant] = summary

    selected = max(variants, key=lambda variant: validation_summaries[variant]["mean_reward"])
    summaries = list(validation_summaries.values())
    for variant in dict.fromkeys((variants[0], selected)):
        variant_runs, summary = evaluate_variant(
            variant, policies_by_variant[variant], "test", TEST_SEED, evaluation_episodes
        )
        runs.extend(variant_runs)
        summaries.append(summary)

    return runs, summaries, selected.name


def main():
    parser = argparse.ArgumentParser(description="Porownanie hiperparametrow Q-learningu.")
    parser.add_argument("--episodes", type=int, default=TRAINING_EPISODES, help="Liczba partii bazowego treningu")
    parser.add_argument("--evaluation-episodes", type=int, default=EVALUATION_EPISODES)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if args.episodes < 4 or args.evaluation_episodes < 1:
        parser.error("--episodes musi wynosic co najmniej 4, a --evaluation-episodes co najmniej 1.")

    runs, summaries, selected = compare_hyperparameters(
        training_variants(args.episodes), args.evaluation_episodes
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(args.output_dir / "hyperparameter_tuning_runs.csv", runs)
    save_csv(args.output_dir / "hyperparameter_tuning_summary.csv", summaries)

    print(f"Kazdy wariant: {len(TRAINING_SEEDS)} ziaren treningu")
    print(f"Walidacja: ziarno {VALIDATION_SEED}, test: ziarno {TEST_SEED}, po {args.evaluation_episodes} partii")
    print(f"Wybrany wariant wedlug sredniej nagrody w walidacji: {selected}\n")
    print("Zbior       Wariant           Epizody  Alpha  Gamma  Eps. konc.  Nagroda  Przeoczone  Bledne odrz.")
    for row in summaries:
        print(
            f"{row['split']:<11} {row['variant']:<17} {row['training_episodes']:>7}"
            f" {row['alpha']:>6.2f} {row['gamma']:>6.2f} {row['end_epsilon']:>11.2f}"
            f" {row['mean_reward']:+8.3f} {row['missed_defect_rate_pct']:>10.2f}%"
            f" {row['false_rejection_rate_pct']:>12.2f}%"
        )
    print(f"\nWyniki zapisano w: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
