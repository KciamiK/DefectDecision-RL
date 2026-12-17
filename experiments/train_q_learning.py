import argparse
import random
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detailed_scanner import DEFAULT_DETAILED_ERROR
from q_learning_agent import DEFAULT_ALPHA, DEFAULT_GAMMA, QLearningAgent
from quality_env import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_INSPECTION_BUDGET,
    QualityControlEnv,
    RewardConfig,
)
from scanner import DEFAULT_BASIC_ERROR


TRAINING_EPISODES = 2000
EVALUATION_EPISODES = 200
START_EPSILON = 1.0
END_EPSILON = 0.05


def experiment_seeds(seed):
    rng = random.Random(seed)
    return tuple(rng.getrandbits(64) for _ in range(4))


def run_episode(env, agent, *, epsilon=0.0, learn=False):
    state = env.reset()
    total_reward = 0

    while not env.done:
        action = agent.choose_action(state, env.valid_actions(), epsilon)
        next_state, reward, _, _ = env.step(action)
        if learn:
            agent.update(state, action, reward, next_state, env.valid_actions())
        total_reward += reward
        state = next_state

    return total_reward


def train(agent, env, episode_count, *, start_epsilon=START_EPSILON, end_epsilon=END_EPSILON, progress_callback=None):
    if not (0 <= start_epsilon <= 1 and 0 <= end_epsilon <= 1):
        raise ValueError("Poczatkowy i koncowy epsilon musza byc od 0 do 1.")
    rewards = []
    decay_steps = max(1, episode_count - 1)

    for episode_index in range(episode_count):
        progress = episode_index / decay_steps
        epsilon = start_epsilon - (start_epsilon - end_epsilon) * progress
        rewards.append(run_episode(env, agent, epsilon=epsilon, learn=True))
        if progress_callback is not None:
            progress_callback(episode_index + 1, episode_count)

    return rewards


def evaluate(agent, env_seed, action_seed, **env_options):
    env = QualityControlEnv(seed=env_seed, **env_options)
    policy = QLearningAgent(seed=action_seed)
    policy.q_values = agent.q_values

    return mean(
        run_episode(env, policy) for _ in range(EVALUATION_EPISODES)
    )


def main():
    parser = argparse.ArgumentParser(description="Trening tablicowego Q-learningu.")
    parser.add_argument("--episodes", type=int, default=TRAINING_EPISODES)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--inspection-budget", type=int, default=DEFAULT_INSPECTION_BUDGET)
    parser.add_argument("--basic-error", type=float, default=DEFAULT_BASIC_ERROR)
    parser.add_argument("--detailed-error", type=float, default=DEFAULT_DETAILED_ERROR)
    defaults = RewardConfig()
    parser.add_argument("--reward-accept-good", type=int, default=defaults.accept_good)
    parser.add_argument("--reward-accept-defective", type=int, default=defaults.accept_defective)
    parser.add_argument("--reward-reject-good", type=int, default=defaults.reject_good)
    parser.add_argument("--reward-reject-defective", type=int, default=defaults.reject_defective)
    parser.add_argument("--reward-inspect", type=int, default=defaults.inspect)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--start-epsilon", type=float, default=START_EPSILON)
    parser.add_argument("--end-epsilon", type=float, default=END_EPSILON)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes musi byc liczba dodatnia.")

    training_env_seed, training_action_seed, evaluation_env_seed, evaluation_action_seed = (
        experiment_seeds(args.seed)
    )
    env_options = {
        "batch_size": args.batch_size,
        "inspection_budget": args.inspection_budget,
        "basic_error": args.basic_error,
        "detailed_error": args.detailed_error,
        "rewards": RewardConfig(
            accept_good=args.reward_accept_good,
            accept_defective=args.reward_accept_defective,
            reject_good=args.reward_reject_good,
            reject_defective=args.reward_reject_defective,
            inspect=args.reward_inspect,
        ),
    }
    try:
        training_env = QualityControlEnv(seed=training_env_seed, **env_options)
        agent = QLearningAgent(alpha=args.alpha, gamma=args.gamma, seed=training_action_seed)
        before_training = evaluate(
            agent, evaluation_env_seed, evaluation_action_seed, **env_options
        )
        training_rewards = train(
            agent, training_env, args.episodes,
            start_epsilon=args.start_epsilon, end_epsilon=args.end_epsilon,
        )
        after_training = evaluate(
            agent, evaluation_env_seed, evaluation_action_seed, **env_options
        )
    except ValueError as error:
        parser.error(str(error))

    window = min(100, max(1, args.episodes // 2))
    print(f"Epizody treningowe: {args.episodes}, ziarno: {args.seed}")
    print(f"Liczba partii na okres: {window}")
    print(f"Srednia nagroda na poczatku: {mean(training_rewards[:window]):+.2f}")
    if args.episodes > 1:
        print(f"Srednia nagroda na koncu:    {mean(training_rewards[-window:]):+.2f}")
    print()
    print(f"Ewaluacja na {EVALUATION_EPISODES} osobnych partiach (epsilon = 0)")
    print(f"Srednia nagroda przed treningiem: {before_training:+.3f}")
    print(f"Srednia nagroda po treningu:      {after_training:+.3f}")
    print(f"Roznica:                         {after_training - before_training:+.3f}")


if __name__ == "__main__":
    main()
