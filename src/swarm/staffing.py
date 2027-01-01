"""Decides how many robots each zone should have."""

import numpy as np


def robots_needed(load: np.ndarray, margin: float = 1) -> np.ndarray:
    """Square-root staffing: average load plus a safety margin."""
    return load + margin * np.sqrt(load)


def share_robots(need: np.ndarray, num_robots: int) -> np.ndarray:
    """Share exactly num_robots whole robots in proportion to need."""
    if (need < 0).any() or need.sum() == 0:
        raise ValueError("need must be 0 or more, with at least one zone above 0")
    fair = need * num_robots / need.sum()
    robots = np.floor(fair).astype(int)
    leftover = num_robots - robots.sum()
    decimals = fair - robots
    biggest_first = np.argsort(-decimals, kind="stable")  # ties: lower zone first
    robots[biggest_first[:leftover]] += 1
    return robots
