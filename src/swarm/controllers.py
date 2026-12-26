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

    def __init__(self, config: SimConfig, rates: list[float]):
        self.config = config
        self.rates = np.array(rates, dtype=float)  # average boxes per step

    def act(self, state: State) -> np.ndarray:
        need = robots_needed(self.rates / self.config.mu)
        target = share_robots(need, self.config.num_robots)
        spare = np.maximum(state.present - target, 0)
        short = np.maximum(target - state.present, 0)
        return plan_transfers(spare, short, self.config.tau)