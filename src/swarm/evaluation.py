"""Runs one controller on many seeds and measures how long boxes wait."""

from dataclasses import dataclass

import numpy as np

from swarm.arrivals import sample_arrivals
from swarm.config import SimConfig
from swarm.controllers import equal_start
from swarm.runner import run_episode
from swarm.waits import box_waits


@dataclass(frozen=True)
class Scenario:
    """One situation. Only boxes arriving from first_step to last_step count."""

    name: str
    rates: np.ndarray  # (steps x zones)
    first_step: int
    last_step: int


def average_wait(
    arrivals: np.ndarray, served: np.ndarray, first_step: int, last_step: int
) -> float:
    """Average wait of the boxes that arrived from first_step to last_step."""
    steps = np.arange(1, len(arrivals) + 1)
    arrived_at = np.concatenate([np.repeat(steps, zone) for zone in arrivals.T])
    counted = (arrived_at >= first_step) & (arrived_at <= last_step)
    return float(box_waits(arrivals, served)[counted].mean())


def run_seeds(make_controller, scenario: Scenario, seeds, config: SimConfig):
    """Run one controller on every seed. Returns (waits, trips), one per seed."""
    waits, trips = [], []
    for seed in seeds:
        arrivals = sample_arrivals(scenario.rates, seed)
        controller = make_controller(scenario)  # new one: no memory of other seeds
        result = run_episode(controller, config, equal_start(config), arrivals)
        waits.append(
            average_wait(
                arrivals, result.served, scenario.first_step, scenario.last_step
            )
        )
        trips.append(int(result.robots_sent.sum()))
    return np.array(waits), np.array(trips)