from collections import defaultdict
from concurrent.futures import CancelledError, Future
from dataclasses import dataclass
from queue import Empty, SimpleQueue
from statistics import mean, stdev
from threading import Event, Thread

from compare_agents import baseline_policies, compare, train_policy
from train_q_learning import END_EPSILON, START_EPSILON, TRAINING_EPISODES, experiment_seeds

from detailed_scanner import DEFAULT_DETAILED_ERROR
from q_learning_agent import DEFAULT_ALPHA, DEFAULT_GAMMA, QLearningAgent
from quality_env import DEFAULT_BATCH_SIZE, DEFAULT_INSPECTION_BUDGET, QualityControlEnv, RewardConfig
from scanner import DEFAULT_BASIC_ERROR

from .simulation import Simulation


Q_LEARNING = "Q-learning"
DEFAULT_SEED = 2026
AGENTS = {Q_LEARNING: Q_LEARNING, "Heuristic": "Heurystyczny", "Random": "Losowy"}


@dataclass(frozen=True)
class EnvironmentConfig:
    batch_size: int = DEFAULT_BATCH_SIZE
    inspection_budget: int = DEFAULT_INSPECTION_BUDGET
    basic_error: float = DEFAULT_BASIC_ERROR
    detailed_error: float = DEFAULT_DETAILED_ERROR
    rewards: RewardConfig = RewardConfig()

    def options(self):
        return vars(self)


@dataclass(frozen=True)
class TrainingConfig:
    episodes: int = TRAINING_EPISODES
    alpha: float = DEFAULT_ALPHA
    gamma: float = DEFAULT_GAMMA
    start_epsilon: float = START_EPSILON
    end_epsilon: float = END_EPSILON
    seed: int = DEFAULT_SEED


class BackgroundJob:
    def __init__(self, work):
        self.cancelled = Event()
        self.messages = SimpleQueue()
        self.future = Future()

        def run():
            try:
                result = work(self.checkpoint)
            except Exception as error:
                self.future.set_exception(error)
            else:
                self.future.set_result(result)

        self.thread = Thread(target=run)
        self.thread.start()

    def checkpoint(self, current, total):
        if self.cancelled.is_set():
            raise CancelledError()
        if current == 1 or current == total or current % max(1, total // 200) == 0:
            self.messages.put((current, total))

    def progress(self, previous):
        while True:
            try:
                previous = self.messages.get_nowait()
            except Empty:
                return previous

    def close(self):
        self.cancelled.set()
        self.thread.join()


def comparison_rows(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["agent"]].append(row)

    table = []
    for agent, rows in groups.items():
        rewards = [row["reward"] for row in rows]
        accuracies = [row["correct"] / row["decisions"] for row in rows]
        inspections = [row["inspections"] for row in rows]
        fp = sum(row["false_rejections"] for row in rows)
        fn = sum(row["missed_defects"] for row in rows)
        table.append({
            "agent": agent, "total": sum(rewards), "mean": mean(rewards),
            "reward_sd": stdev(rewards) if len(rows) > 1 else None,
            "accuracy": mean(accuracies), "accuracy_sd": stdev(accuracies) if len(rows) > 1 else None,
            "tp": sum(row["defective"] for row in rows) - fn,
            "tn": sum(row["good"] for row in rows) - fp, "fp": fp, "fn": fn,
            "inspections": sum(inspections), "inspection_mean": mean(inspections),
            "inspection_sd": stdev(inspections) if len(rows) > 1 else None,
        })
    return table


class ExperimentSession:
    def __init__(self, environment, training, evaluation_seed, strategy=Q_LEARNING):
        self.environment = environment
        self.training = training
        self.evaluation_seed = evaluation_seed
        self.strategy = strategy
        self.learned_values = None
        self.trained_for = None
        self.job = None
        self.job_kind = None
        self.progress = (0, 0)
        self.status = ""
        self.comparison = None
        self.simulation = self.new_simulation()

    @property
    def compatible(self):
        return self.trained_for == (self.environment, self.training)

    @property
    def can_play(self):
        return self.strategy != Q_LEARNING or self.compatible

    def new_simulation(self):
        _, _, env_seed, action_seed = experiment_seeds(self.evaluation_seed)
        policy = self.policies(action_seed)[self.strategy]
        env = QualityControlEnv(seed=env_seed, **self.environment.options())
        return Simulation(env, policy, seed=self.evaluation_seed)

    def policies(self, action_seed):
        policies = baseline_policies(action_seed)
        policy = QLearningAgent(seed=action_seed)
        if self.compatible:
            policy.q_values = self.learned_values
        policies[Q_LEARNING] = policy
        return policies

    def apply(self, environment, training, evaluation_seed, strategy):
        self.environment, self.training = environment, training
        self.evaluation_seed, self.strategy = evaluation_seed, strategy
        self.simulation = self.new_simulation()
        self.comparison = None
        self.job_kind = None
        self.progress = (0, 0)
        self.status = ("Ustawienia zastosowane. Możesz rozpocząć partię." if self.can_play else
                       "Polityka dotyczy innych ustawień. Wytrenuj agenta dla aktualnej konfiguracji.")

    def train(self):
        if self.job is not None:
            return
        env, training = self.environment, self.training
        _, _, _, action_seed = experiment_seeds(self.evaluation_seed)

        def work(report):
            policy, _ = train_policy(training.episodes, training.seed, action_seed, alpha=training.alpha,
                                     gamma=training.gamma, start_epsilon=training.start_epsilon,
                                     end_epsilon=training.end_epsilon, progress_callback=report, **env.options())
            return (env, training), policy.q_values

        self.start_job("train", training.episodes, work)

    def compare(self, names, count, seed, *, current_batch=False):
        if self.job is not None:
            return
        if not names or count < 1:
            raise ValueError("Wybierz agenta i podaj dodatnią liczbę partii.")
        if Q_LEARNING in names and not self.compatible:
            raise ValueError("Q-learning wymaga treningu dla używanych ustawień.")
        _, _, env_seed, action_seed = experiment_seeds(seed)
        all_policies = self.policies(action_seed)
        selected = {name: all_policies[name] for name in names}
        initial = self.simulation.batch_environment_state if current_batch else None
        batch_number = self.simulation.batch_number if current_batch else None
        env_options = self.environment.options()

        def work(report):
            records = compare(selected, env_seed, count, initial_rng_state=initial,
                              progress_callback=report, **env_options)
            return count, seed, batch_number, comparison_rows(records)

        self.comparison = None
        self.start_job("compare", count, work)

    def start_job(self, kind, count, work):
        self.job_kind = kind
        self.progress = (0, count)
        self.status = "Trwa trening Q-learningu." if kind == "train" else "Trwa porównanie agentów."
        self.job = BackgroundJob(work)

    def poll(self):
        if self.job is None:
            return
        self.progress = self.job.progress(self.progress)
        if not self.job.future.done():
            return
        try:
            result = self.job.future.result()
        except Exception as error:
            self.status = f"Zadanie przerwane: {error}"
        else:
            if self.job_kind == "train":
                self.trained_for, self.learned_values = result
                if self.strategy == Q_LEARNING and not self.simulation.history:
                    self.simulation.policy.q_values = self.learned_values
                self.status = "Trening zakończony. Polityka jest gotowa do użycia."
            else:
                self.comparison = result
                self.status = "Porównanie zakończone."
        finally:
            self.job.close()
            self.job = None

    def next_batch(self, *, replay=False):
        if not replay and self.strategy == Q_LEARNING and self.compatible:
            self.simulation.policy.q_values = self.learned_values
        self.simulation.start_batch(replay=replay)

    def close(self):
        if self.job is not None:
            self.job.close()
