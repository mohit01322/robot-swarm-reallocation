"""Box arrivals: average rates for each scenario, then actual counts."""

import numpy as np


def constant_rates(num_steps: int, base: list[float]) -> np.ndarray:
    """Same rates in every step. Row 0 is step 1, one column per zone."""
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1")
    return np.tile(np.array(base, dtype=float), (num_steps, 1))


def add_shock(
    rates: np.ndarray, zone: int, shock_rate: float, first_step: int, last_step: int
) -> np.ndarray:
    """Copy of rates where one zone jumps to shock_rate. Both steps included."""
    if not 0 <= zone < rates.shape[1]:
        raise ValueError("zone is not a real zone")
    if not 1 <= first_step <= last_step <= len(rates):
        raise ValueError("shock steps must fit inside the run")
    rates = rates.copy()
    rates[first_step - 1 : last_step, zone] = shock_rate
    return rates


def shock_rates(
    num_steps: int,
    base: list[float],
    zone: int,
    shock_rate: float,
    first_step: int,
    last_step: int,
) -> np.ndarray:
    """Steady demand, except that one zone jumps for a while."""
    rates = constant_rates(num_steps, base)
    return add_shock(rates, zone, shock_rate, first_step, last_step)

def drift_rates(num_steps: int, start: list[float], end: list[float]) -> np.ndarray:
    """Rates slide in a straight line from start (step 1) to end (last step)."""
    if num_steps < 2:
        raise ValueError("a drift needs at least 2 steps")
    if len(start) != len(end):
        raise ValueError("start and end need one rate per zone")
    return np.linspace(start, end, num_steps)


def sample_arrivals(rates: np.ndarray, seed: int) -> np.ndarray:
    """Turn average rates into actual box counts. Same seed, same boxes."""
    if (rates < 0).any():
        raise ValueError("rates cannot be negative")
    rng = np.random.default_rng(seed)
    return rng.poisson(rates)