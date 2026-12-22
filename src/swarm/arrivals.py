"""Box arrivals: average rates for each scenario, then actual counts."""

import numpy as np


def constant_rates(num_steps: int, base: list[float]) -> np.ndarray:
    """Same rates in every step. Row 0 is step 1, one column per zone."""
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1")
    return np.tile(np.array(base, dtype=float), (num_steps, 1))


def shock_rates(
    num_steps: int,
    base: list[float],
    zone: int,
    shock_rate: float,
    first_step: int,
    last_step: int,
) -> np.ndarray:
    """One zone jumps to shock_rate from first_step to last_step, both included."""
    if not 0 <= zone < len(base):
        raise ValueError("zone is not a real zone")
    if not 1 <= first_step <= last_step <= num_steps:
        raise ValueError("shock steps must fit inside the run")
    rates = constant_rates(num_steps, base)
    rates[first_step - 1 : last_step, zone] = shock_rate
    return rates