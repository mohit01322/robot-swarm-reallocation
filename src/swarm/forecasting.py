"""Forecasters: they watch past boxes and predict how many come next."""

import numpy as np


class Holt:
    """Holt's method: a level (average now) and a trend (change per step)."""

    def __init__(self, start_level: list[float], alpha: float, beta: float):
        if not (0 < alpha <= 1 and 0 <= beta <= 1):
            raise ValueError("alpha must be above 0, and both at most 1")
        self.alpha = alpha
        self.beta = beta
        self.level = np.array(start_level, dtype=float)  # one number per zone
        self.trend = np.zeros_like(self.level)

    def update(self, boxes: np.ndarray) -> None:
        """Learn from the boxes that arrived in the step that just ended."""
        expected = self.level + self.trend
        new_level = self.alpha * boxes + (1 - self.alpha) * expected
        rise = new_level - self.level
        self.trend = self.beta * rise + (1 - self.beta) * self.trend
        self.level = new_level

    def forecast(self, h: int) -> np.ndarray:
        """Average boxes expected h steps from now, one number per zone."""
        return np.maximum(self.level + h * self.trend, 0)

    def restart(self, zone: int, new_level: float) -> None:
        """Forget the past of one zone and start again from a new level."""
        self.level[zone] = new_level
        self.trend[zone] = 0

class Cusum:
    """A guard for one zone: raises an alarm when demand jumps up or down."""

    def __init__(self, normal: float, slack: float, threshold: float):
        if slack < 0 or threshold <= 0:
            raise ValueError("slack can't be negative, threshold must be above 0")
        self.slack = slack
        self.threshold = threshold
        self._start_fresh(normal)

    def _start_fresh(self, normal: float) -> None:
        """Believe a new normal, with no worry yet."""
        self.normal = normal
        self.high = 0  # worry about too many boxes
        self.low = 0  # worry about too few boxes
        self.high_boxes = []  # boxes seen since high was last 0
        self.low_boxes = []  # boxes seen since low was last 0

    def update(self, boxes: float) -> bool:
        """Watch one step. True means alarm: demand has jumped."""
        self.high = max(self.high + boxes - (self.normal + self.slack), 0)
        self.low = max(self.low + (self.normal - self.slack) - boxes, 0)
        self.high_boxes = self.high_boxes + [boxes] if self.high > 0 else []
        self.low_boxes = self.low_boxes + [boxes] if self.low > 0 else []

        if self.high > self.threshold:
            self._start_fresh(normal=float(np.mean(self.high_boxes)))
            return True
        if self.low > self.threshold:
            self._start_fresh(normal=float(np.mean(self.low_boxes)))
            return True
        return False

class HoltWithCusum:
    """Holt, plus one CUSUM guard per zone that restarts it after a jump."""

    def __init__(self, holt: Holt, slack: float, threshold: float):
        self.holt = holt
        self.guards = [Cusum(level, slack, threshold) for level in holt.level]

    def update(self, boxes: np.ndarray) -> list[bool]:
        """Learn from one step. Returns which zones raised an alarm."""
        self.holt.update(boxes)
        alarms = [guard.update(count) for guard, count in zip(self.guards, boxes)]
        for zone, alarm in enumerate(alarms):
            if alarm:
                self.holt.restart(zone, self.guards[zone].normal)
        return alarms

    def forecast(self, h: int) -> np.ndarray:
        """Average boxes expected h steps from now, one number per zone."""
        return self.holt.forecast(h)

class TrueRates:
    """A cheat for comparison only: it is told the true average rates."""

    def __init__(self, rates: np.ndarray):
        self.rates = rates  # (steps x zones), row 0 = step 1
        self.steps_done = 0

    def update(self, boxes: np.ndarray) -> None:
        """Ignore the boxes. Only remember that one more step is over."""
        self.steps_done += 1

    def forecast(self, h: int) -> np.ndarray:
        """True averages h steps from now. After the last step, repeat it."""
        row = min(self.steps_done + h - 1, len(self.rates) - 1)
        return self.rates[row]