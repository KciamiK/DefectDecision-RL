import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from q_learning_agent import QLearningAgent
from quality_env import ACCEPT, INSPECT, REJECT


def test_choose_action_maximizes_q_over_legal_actions():
    agent = QLearningAgent(seed=42)
    state = (1, 0, "H", None)
    agent.q_values[state, ACCEPT] = -1.0
    agent.q_values[state, REJECT] = -0.5
    agent.q_values[state, INSPECT] = 10.0

    assert agent.choose_action(state, [ACCEPT, REJECT]) == REJECT


def test_choose_action_can_explore_any_legal_action():
    agent = QLearningAgent(seed=42)
    state = (10, 4, "H", None)
    agent.q_values[state, REJECT] = 10.0
    valid_actions = [ACCEPT, REJECT, INSPECT]

    choices = {
        agent.choose_action(state, valid_actions, epsilon=1.0)
        for _ in range(20)
    }

    assert choices == set(valid_actions)


def test_choose_action_breaks_ties_reproducibly():
    first_agent = QLearningAgent(seed=42)
    second_agent = QLearningAgent(seed=42)
    state = (10, 4, "H", None)
    valid_actions = [ACCEPT, REJECT, INSPECT]

    first_choices = [first_agent.choose_action(state, valid_actions) for _ in range(20)]
    second_choices = [second_agent.choose_action(state, valid_actions) for _ in range(20)]

    assert first_choices == second_choices
    assert len(set(first_choices)) > 1


def test_update_uses_only_reward_at_end_of_episode():
    agent = QLearningAgent()
    state = (1, 0, "H", None)

    assert agent.value(state, REJECT) == 0.0
    agent.update(state, REJECT, -4, None, [])

    assert agent.value(state, REJECT) == pytest.approx(-0.4)
    assert agent.value(state, ACCEPT) == 0.0


def test_update_looks_ahead_at_legal_actions_only():
    agent = QLearningAgent()
    state = (10, 4, "H", None)
    next_state = (10, 3, "H", "+")
    agent.q_values[next_state, REJECT] = 2.0
    agent.q_values[next_state, INSPECT] = 10.0

    agent.update(state, INSPECT, -1, next_state, [ACCEPT, REJECT])

    assert agent.value(state, INSPECT) == pytest.approx(0.09)
