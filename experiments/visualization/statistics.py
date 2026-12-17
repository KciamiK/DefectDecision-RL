from collections import Counter
from dataclasses import dataclass, field

from quality_env import ACCEPT, INSPECT


def decision_outcome(action, correct):
    if action == INSPECT:
        return None
    if action == ACCEPT:
        return "TN" if correct else "FN"
    return "TP" if correct else "FP"


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


@dataclass
class BatchStatistics:
    outcomes: Counter = field(default_factory=Counter)
    inspections: int = 0
    rewards: list[int] = field(default_factory=lambda: [0])

    def record(self, action, reward, outcome):
        if action == INSPECT:
            self.inspections += 1
        else:
            self.outcomes[outcome] += 1
        self.rewards.append(self.total_reward + reward)

    @property
    def total_reward(self):
        return self.rewards[-1]

    @property
    def accepted(self):
        return self.outcomes["TN"] + self.outcomes["FN"]

    @property
    def rejected(self):
        return self.outcomes["TP"] + self.outcomes["FP"]

    @property
    def correct(self):
        return self.outcomes["TP"] + self.outcomes["TN"]

    @property
    def incorrect(self):
        return self.outcomes["FP"] + self.outcomes["FN"]

    def metrics(self):
        tp, tn, fp, fn = (self.outcomes[key] for key in ("TP", "TN", "FP", "FN"))
        decided = self.accepted + self.rejected
        return {
            "Skuteczność": ratio(self.correct, decided),
            "Precyzja": ratio(tp, tp + fp),
            "Czułość": ratio(tp, tp + fn),
            "F1": ratio(2 * tp, 2 * tp + fp + fn),
            "Przeoczone wady": ratio(fn, tp + fn),
            "Błędne odrzucenia": ratio(fp, fp + tn),
            "Śr. nagroda": ratio(self.total_reward, decided),
        }
