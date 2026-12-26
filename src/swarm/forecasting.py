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