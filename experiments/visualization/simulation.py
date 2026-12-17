from dataclasses import dataclass

from quality_env import INSPECT

from .statistics import BatchStatistics, decision_outcome


Observation = tuple[int, int, str, str | None]


@dataclass(frozen=True)
class Decision:
    number: int
    plate_number: int
    before: Observation
    after: Observation | None
    available: tuple[int, ...]
    values: tuple[tuple[int, float], ...]
    action: int
    reward: int
    remaining_budget: int
    outcome: str | None

    @property
    def q_value(self):
        return dict(self.values).get(self.action)

    @property
    def detailed_scan(self):
        if self.action == INSPECT:
            return self.after[3]
        return self.before[3]


class Simulation:
    def __init__(self, env, policy, seed=None):
        self.env = env
        self.policy = policy
        self.seed = seed
        self.batch_number = 0
        self.start_batch()

    def start_batch(self, *, replay=False):
        action_rng = getattr(self.policy, "rng", None)
        if replay:
            self.env.rng.setstate(self._batch_env_rng_state)
            if action_rng is not None:
                action_rng.setstate(self._batch_action_rng_state)
        else:
            self._batch_env_rng_state = self.env.rng.getstate()
            self._batch_action_rng_state = action_rng.getstate() if action_rng is not None else None
            self.batch_number += 1

        self.state = self.env.reset()
        self.history = []
        self.stats = BatchStatistics()

    @property
    def plate(self):
        return self.env.plates[min(self.env.index, self.env.batch_size - 1)]

    @property
    def batch_environment_state(self):
        return self._batch_env_rng_state

    def available_q_values(self):
        value = getattr(self.policy, "value", None)
        if value is None or self.state is None:
            return {}
        return {action: value(self.state, action) for action in self.env.valid_actions()}

    def advance(self):
        if self.state is None:
            return None

        before = self.state
        number = self.plate.number
        available = tuple(self.env.valid_actions())
        values = tuple(self.available_q_values().items())
        action = self.policy.choose_action(before, available)
        self.state, reward, _, info = self.env.step(action)
        outcome = decision_outcome(action, info.get("correct"))
        decision = Decision(len(self.history) + 1, number, before, self.state, available, values,
                            action, reward, self.env.remaining_budget, outcome)
        self.stats.record(action, reward, outcome)
        self.history.append(decision)
        return decision
