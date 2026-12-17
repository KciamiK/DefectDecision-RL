import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from compare_agents import compare, train_policy
from train_q_learning import experiment_seeds
from visualization.experiments import AGENTS, Q_LEARNING, EnvironmentConfig, ExperimentSession, TrainingConfig


def finish_job(session):
    session.job.future.result(timeout=10)
    session.poll()
    assert session.job is None


def test_training_progress_preserves_q_table_and_training_rewards():
    seed = 2026
    _, _, _, action_seed = experiment_seeds(seed)
    progress = []
    first, first_rewards = train_policy(40, seed, action_seed)
    watched, watched_rewards = train_policy(40, seed, action_seed,
                                          progress_callback=lambda current, total: progress.append((current, total)))
    assert first_rewards == watched_rewards
    assert first.q_values == watched.q_values
    assert progress == [(current, 40) for current in range(1, 41)]


def test_changed_environment_blocks_q_learning_but_allows_baselines():
    environment = EnvironmentConfig()
    training = TrainingConfig(episodes=60)
    session = ExperimentSession(environment, training, 2026)
    try:
        assert not session.can_play
        session.train()
        finish_job(session)
        assert session.can_play and session.progress == (60, 60)
        original_table = session.learned_values
        session.next_batch()
        assert session.simulation.policy.q_values is original_table
        session.apply(environment, training, 2031, Q_LEARNING)
        assert session.compatible and session.can_play

        changed = replace(environment, inspection_budget=0)
        session.apply(changed, training, 2031, Q_LEARNING)
        assert not session.can_play and session.simulation.env.inspection_budget == 0
        with pytest.raises(ValueError, match="wymaga treningu"):
            session.compare(tuple(AGENTS), 3, 2026)
        session.apply(changed, training, 2031, "Heuristic")
        assert session.can_play and session.simulation.available_q_values() == {}
        assert session.simulation.advance().q_value is None
        session.train()
        finish_job(session)
        assert session.compatible
    finally:
        session.close()


def test_comparison_replays_selected_batch_for_every_policy(monkeypatch):
    import compare_agents

    session = ExperimentSession(EnvironmentConfig(), TrainingConfig(episodes=50), 2026)
    session.next_batch()
    source = session.simulation.env
    plates = source.plates.copy()
    scans = (source._basic_scans.copy(), source._detailed_scans.copy())
    seen = []
    original_measure = compare_agents.measure_episode

    def measure(env, policy):
        result = original_measure(env, policy)
        seen.append((env, env.plates, env._basic_scans, env._detailed_scans))
        return result

    monkeypatch.setattr(compare_agents, "measure_episode", measure)
    try:
        session.train()
        finish_job(session)
        session.compare(tuple(AGENTS), 1, 7002, current_batch=True)
        finish_job(session)
        count, seed, batch, rows = session.comparison
        assert (count, seed, batch) == (1, 7002, 2)
        assert len({id(run[0]) for run in seen}) == 3
        assert all(run[1:] == (plates, *scans) for run in seen)
        assert session.simulation.env is source and source.index == 0
        for row in rows:
            assert row["tp"] + row["tn"] + row["fp"] + row["fn"] == 10
            assert row["total"] == row["mean"] and row["reward_sd"] is None
    finally:
        session.close()


def test_batch_comparison_progress_before_summarizing():
    session = ExperimentSession(EnvironmentConfig(), TrainingConfig(episodes=80), 2026)
    progress = []
    try:
        records = compare({"Random": session.policies(81)["Random"]}, 2026, 3,
                          progress_callback=lambda current, total: progress.append((current, total)))
        assert [row["episode"] for row in records] == [1, 2, 3]
        assert progress == [(1, 3), (2, 3), (3, 3)]
    finally:
        session.close()
