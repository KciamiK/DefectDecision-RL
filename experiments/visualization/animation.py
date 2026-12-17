from dataclasses import dataclass

from plate import Plate
from quality_env import INSPECT

from .simulation import Decision


@dataclass(frozen=True)
class Transition:
    start: int
    duration: int
    plate: Plate
    decision: Decision | None = None

    def progress(self, now):
        return min(1.0, max(0.0, (now - self.start) / self.duration))


class Animation:
    def __init__(self):
        self.enabled = True
        self.transition = None

    def begin(self, now, speed, plate, decision=None):
        if not self.enabled:
            return
        if decision is None:
            duration = 350
        elif decision.action == INSPECT:
            duration = 730
        else:
            duration = 790
        self.transition = Transition(now, round(duration / speed), plate, decision)

    def active(self, now):
        if self.transition is not None and self.transition.progress(now) >= 1:
            self.skip()
        return self.transition

    def skip(self):
        self.transition = None

    def toggle(self):
        self.enabled = not self.enabled
        self.skip()
