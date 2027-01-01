"""Controllers: they look at the state and decide which robots move."""

import numpy as np

from swarm.config import SimConfig
from swarm.staffing import robots_needed, share_robots
from swarm.state import State
from swarm.transfers import plan_transfers

def equal_start(config: SimConfig) -> list[int]:
    """Spread the robots evenly. The first zones get one extra if needed."""
    share, extra = divmod(config.num_robots, config.num_zones)
    return [share + 1 if z < extra else share for z in range(config.num_zones)]


class EqualSplit:
    """Baseline: robots stay where they started. Nobody ever moves."""

    def act(self, state: State) -> np.ndarray:
        num_zones = len(state.present)
        return np.zeros((num_zones, num_zones), dtype=int)

class SquareRootStaffing:
    """Baseline: staff each zone for its average demand. Ignores the queues."""

    def __init__(self, config: SimConfig, rates: list[float], margin: float = 1):
        self.config = config
        self.rates = np.array(rates, dtype=float)  # average boxes per step
        self.margin = margin  # how big the safety margin is

    def act(self, state: State) -> np.ndarray:
        need = robots_needed(self.rates / self.config.mu, self.margin)
        target = share_robots(need, self.config.num_robots)
        spare = np.maximum(state.present - target, 0)
        short = np.maximum(target - state.present, 0)
        return plan_transfers(spare, short, self.config.tau)


class QueueAwareStaffing:
    """Baseline: also counts waiting boxes and robots already on the way."""

    def __init__(
        self, config: SimConfig, rates: list[float], clear_steps: int, margin: float = 1
    ):
        self.config = config
        self.rates = np.array(rates, dtype=float)  # average boxes per step
        self.clear_steps = clear_steps  # aim to clear a queue in this many steps
        self.margin = margin  # how big the safety margin is

    def act(self, state: State) -> np.ndarray:
        boxes_per_step = self.rates + state.queue / self.clear_steps
        need = robots_needed(boxes_per_step / self.config.mu, self.margin)
        target = share_robots(need, self.config.num_robots)

        coming = np.zeros_like(state.present)  # robots walking to each zone
        for destination, _ in state.in_transit:
            coming[destination] += 1
        expected = state.present + coming

        spare = np.minimum(np.maximum(expected - target, 0), state.present)
        short = np.maximum(target - expected, 0)
        return plan_transfers(spare, short, self.config.tau)


class WithForecast:
    """Gives a staffing baseline fresh rates from a forecaster at every step."""

    def __init__(self, controller, forecaster, steps_ahead: int):
        self.controller = controller  # SquareRootStaffing or QueueAwareStaffing
        self.forecaster = forecaster  # anything with update() and forecast(h)
        self.steps_ahead = steps_ahead

    def act(self, state: State) -> np.ndarray:
        if state.arrived is not None:
            self.forecaster.update(state.arrived)
        rates = self.forecaster.forecast(self.steps_ahead)
        self.controller.rates = np.maximum(rates, 0.01)  # all zeros can't be shared
        return self.controller.act(state)