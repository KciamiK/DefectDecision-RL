import argparse
import random
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from q_learning_agent import QLearningAgent
from quality_env import QualityControlEnv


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


def train(agent, env, episode_count):
    rewards = []
    decay_steps = max(1, episode_count - 1)

    for episode_index in range(episode_count):
        progress = episode_index / decay_steps
        epsilon = START_EPSILON - (START_EPSILON - END_EPSILON) * progress
        rewards.append(run_episode(env, agent, epsilon=epsilon, learn=True))

    return rewards


def evaluate(agent, env_seed, action_seed):
    env = QualityControlEnv(seed=env_seed)
    policy = QLearningAgent(seed=action_seed)
    policy.q_values = agent.q_values

    return mean(
        run_episode(env, policy) for _ in range(EVALUATION_EPISODES)
    )


def main():
    parser = argparse.ArgumentParser(description="Trening tablicowego Q-learningu.")
    parser.add_argument("--episodes", type=int, default=TRAINING_EPISODES)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes musi byc liczba dodatnia.")

    training_env_seed, training_action_seed, evaluation_env_seed, evaluation_action_seed = (
        experiment_seeds(args.seed)
    )
    training_env = QualityControlEnv(seed=training_env_seed)
    agent = QLearningAgent(seed=training_action_seed)

    before_training = evaluate(agent, evaluation_env_seed, evaluation_action_seed)
    training_rewards = train(agent, training_env, args.episodes)
    after_training = evaluate(agent, evaluation_env_seed, evaluation_action_seed)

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
