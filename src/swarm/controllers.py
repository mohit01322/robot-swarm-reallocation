"""Controllers: they look at the state and decide which robots move."""

import numpy as np

from swarm.config import SimConfig
from swarm.state import State


def equal_start(config: SimConfig) -> list[int]:
    """Spread the robots evenly. The first zones get one extra if needed."""
    share, extra = divmod(config.num_robots, config.num_zones)
    return [share + 1 if z < extra else share for z in range(config.num_zones)]


class EqualSplit:
    """Baseline: robots stay where they started. Nobody ever moves."""

    def act(self, state: State) -> np.ndarray:
        num_zones = len(state.present)
        return np.zeros((num_zones, num_zones), dtype=int)