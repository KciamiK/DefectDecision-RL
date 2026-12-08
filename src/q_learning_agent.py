import random


DEFAULT_ALPHA = 0.1
DEFAULT_GAMMA = 0.95


class QLearningAgent:
    def __init__(self, alpha=DEFAULT_ALPHA, gamma=DEFAULT_GAMMA, seed=None):
        if not (0 <= alpha <= 1 and 0 <= gamma <= 1):
            raise ValueError("Alpha i gamma musza byc od 0 do 1.")
        self.alpha = alpha
        self.gamma = gamma
        self.rng = random.Random(seed)
        self.q_values = {}

    def value(self, state, action):
        return self.q_values.get((state, action), 0.0)

    def choose_action(self, state, valid_actions, epsilon=0.0):
        if not valid_actions:
            raise ValueError("Brak dostepnych akcji.")
        if not 0 <= epsilon <= 1:
            raise ValueError("Epsilon musi byc od 0 do 1.")

        if self.rng.random() < epsilon:
            return self.rng.choice(valid_actions)

        action_values = {
            action: self.value(state, action) for action in valid_actions
        }
        best_value = max(action_values.values())
        best_actions = [
            action for action, value in action_values.items() if value == best_value
        ]
        return self.rng.choice(best_actions)

    def update(self, state, action, reward, next_state, next_valid_actions):
        target = reward

        if next_state is not None:
            best_next_value = max(
                self.value(next_state, next_action)
                for next_action in next_valid_actions
            )
            target += self.gamma * best_next_value

        current_value = self.value(state, action)
        self.q_values[state, action] = current_value + self.alpha * (
            target - current_value
        )
