import argparse
from pathlib import Path

from compare_baselines import RESULTS_DIR, measure_episode, save_csv, summarize
from train_q_learning import END_EPSILON, EVALUATION_EPISODES, START_EPSILON, TRAINING_EPISODES, experiment_seeds, train

from heuristic_agent import HeuristicAgent
from q_learning_agent import DEFAULT_ALPHA, DEFAULT_GAMMA, QLearningAgent
from quality_env import QualityControlEnv
from random_agent import RandomAgent


def baseline_policies(evaluation_action_seed):
    return {
        "Random": RandomAgent(seed=evaluation_action_seed + 1),
        "Heuristic": HeuristicAgent(),
    }


def train_policy(
    episode_count,
    training_seed,
    evaluation_action_seed,
    *,
    alpha=DEFAULT_ALPHA,
    gamma=DEFAULT_GAMMA,
    start_epsilon=START_EPSILON,
    end_epsilon=END_EPSILON,
    progress_callback=None,
    **env_options,
):
    training_env_seed, training_action_seed, _, _ = experiment_seeds(training_seed)
    learner = QLearningAgent(alpha=alpha, gamma=gamma, seed=training_action_seed)
    training_env = QualityControlEnv(seed=training_env_seed, **env_options)
    rewards = train(learner, training_env, episode_count, start_epsilon=start_epsilon,
                    end_epsilon=end_epsilon, progress_callback=progress_callback)

    policy = QLearningAgent(seed=evaluation_action_seed)
    policy.q_values = learner.q_values
    return policy, rewards


def compare(policies, env_seed, episode_count, *, initial_rng_state=None, progress_callback=None, **env_options):
    # Wszystkie srodowiska generuja te same partie i odczyty w tej samej kolejnosci.
    environments = {
        name: QualityControlEnv(seed=env_seed, **env_options) for name in policies
    }
    if initial_rng_state is not None:
        for env in environments.values():
            env.rng.setstate(initial_rng_state)
    records = []

    for episode_number in range(1, episode_count + 1):
        for name, policy in policies.items():
            records.append({
                "agent": name,
                "episode": episode_number,
                **measure_episode(environments[name], policy),
            })
        if progress_callback is not None:
            progress_callback(episode_number, episode_count)

    return records


def main():
    parser = argparse.ArgumentParser(description="Porownanie trzech agentow kontroli jakosci.")
    parser.add_argument("--episodes", type=int, default=TRAINING_EPISODES)
    parser.add_argument("--test-episodes", type=int, default=EVALUATION_EPISODES)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if args.episodes < 1 or args.test_episodes < 1:
        parser.error("--episodes i --test-episodes musza byc liczbami dodatnimi.")

    _, _, evaluation_env_seed, evaluation_action_seed = experiment_seeds(args.seed)
    policies = baseline_policies(evaluation_action_seed)
    policies["Q-learning"], _ = train_policy(args.episodes, args.seed, evaluation_action_seed)
    records = compare(policies, evaluation_env_seed, args.test_episodes)
    summaries = [
        {
            **summarize(records, name),
            "training_episodes": args.episodes,
            "experiment_seed": args.seed,
        }
        for name in policies
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(args.output_dir / "agent_comparison_episodes.csv", records)
    save_csv(args.output_dir / "agent_comparison_summary.csv", summaries)

    print(f"Trening Q-learningu: {args.episodes} partii, ziarno: {args.seed}")
    print(f"Ewaluacja: {args.test_episodes} wspolnych partii na agenta")
    print()
    print("Agent        Nagroda  Skutecznosc  Przeoczone wady  Bledne odrzucenia  Inspekcje")
    for row in summaries:
        print(
            f"{row['agent']:<12} {row['mean_reward']:+7.3f}"
            f" {row['accuracy_pct']:>10.2f}% {row['missed_defect_rate_pct']:>15.2f}%"
            f" {row['false_rejection_rate_pct']:>17.2f}% {row['mean_inspections']:>9.3f}"
        )
    print(f"\nWyniki zapisano w: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
