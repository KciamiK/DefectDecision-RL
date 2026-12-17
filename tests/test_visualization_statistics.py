import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from plate import Plate
from q_learning_agent import QLearningAgent
from quality_env import ACCEPT, INSPECT, REJECT, QualityControlEnv
from visualization.simulation import Simulation


class ScriptedPolicy:
    def __init__(self, actions):
        self.actions = iter(actions)

    def choose_action(self, state, available):
        action = next(self.actions)
        assert action in available
        return action


def test_statistics_count_all_outcomes_and_exclude_inspection(monkeypatch):
    plates = [Plate(1, cracks=1), Plate(2), Plate(3), Plate(4, corrosion=2)]
    monkeypatch.setattr("quality_env.generate_plates", lambda count, seed: plates)
    policy = ScriptedPolicy([INSPECT, REJECT, ACCEPT, REJECT, ACCEPT])
    simulation = Simulation(QualityControlEnv(batch_size=4, inspection_budget=1, seed=2), policy)
    assert set(simulation.stats.metrics().values()) == {None}

    inspection = simulation.advance()
    assert inspection.before[:2] == (4, 1)
    assert inspection.after[:2] == (4, 0)
    assert inspection.outcome is None and inspection.q_value is None
    assert simulation.stats.inspections == 1 and not simulation.stats.outcomes
    assert set(simulation.stats.metrics().values()) == {None}

    assert [simulation.advance().outcome for _ in range(4)] == ["TP", "TN", "FP", "FN"]
    stats = simulation.stats
    assert stats.accepted == stats.rejected == stats.correct == stats.incorrect == 2
    assert stats.rewards == [0, -1, 4, 6, 2, -10]
    assert list(stats.metrics().values()) == [0.5] * 6 + [-2.5]
    assert simulation.available_q_values() == {} and simulation.advance() is None

    simulation.start_batch()
    assert simulation.batch_number == 2 and not simulation.history
    assert simulation.stats.rewards == [0]
    assert simulation.env.remaining_budget == 1


def test_only_true_negatives_leave_positive_class_metrics_undefined(monkeypatch):
    monkeypatch.setattr("quality_env.generate_plates", lambda count, seed: [Plate(1)])
    simulation = Simulation(QualityControlEnv(batch_size=1, inspection_budget=0), ScriptedPolicy([ACCEPT]))
    simulation.advance()
    metrics = simulation.stats.metrics()
    assert metrics["Skuteczność"] == 1
    assert metrics["Błędne odrzucenia"] == 0
    for label in ("Precyzja", "Czułość", "F1", "Przeoczone wady"):
        assert metrics[label] is None


@pytest.mark.parametrize("batch_number", [1, 2])
def test_replay_preserves_scans_q_values_ties_and_action_trace(batch_number):
    agent = QLearningAgent(seed=17)
    simulation = Simulation(QualityControlEnv(seed=42), agent, seed=2026)
    for _ in range(batch_number - 1):
        simulation.advance()
        simulation.start_batch()

    initial = simulation.state
    assert INSPECT in simulation.available_q_values()
    simulation.policy.q_values[initial, INSPECT] = 8.0
    q_table = agent.q_values.copy()
    rng_state = agent.rng.getstate()
    assert simulation.available_q_values()[INSPECT] == 8.0
    assert rng_state == agent.rng.getstate()

    while simulation.state is not None:
        simulation.advance()
    first_run = simulation.history.copy()
    assert first_run[0].action == INSPECT
    assert first_run[0].q_value == 8.0
    assert INSPECT not in first_run[1].available
    assert first_run[-1].after is None

    simulation.start_batch(replay=True)
    assert simulation.state == initial and simulation.batch_number == batch_number
    assert simulation.stats.rewards == [0]
    while simulation.state is not None:
        simulation.advance()
    assert first_run == simulation.history
    assert q_table == agent.q_values
