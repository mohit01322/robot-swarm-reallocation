"""What the warehouse looks like after a step."""

from dataclasses import dataclass

import numpy as np

from swarm.config import SimConfig


@dataclass
class State:
    """Everything the simulator remembers between steps."""

    t: int  # last finished step
    queue: np.ndarray  # queue[z] = boxes waiting in zone z
    present: np.ndarray  # present[z] = robots standing in zone z
    in_transit: list[tuple[int, int]]  # one (destination, arrival step) per robot
    arrived: np.ndarray | None = None  # boxes that came in this step (None before step 1)


def initial_state(config: SimConfig, present: list[int]) -> State:
    """Build the state before step 1: empty queues, nobody walking."""
    state = State(
        t=0,
        queue=np.zeros(config.num_zones, dtype=int),
        present=np.array(present, dtype=int),
        in_transit=[],
    )
    check_state(state, config)
    return state


def check_state(state: State, config: SimConfig) -> None:
    """Raise ValueError if the state breaks an invariant."""
    if len(state.queue) != config.num_zones or len(state.present) != config.num_zones:
        raise ValueError("queue and present need one entry per zone")
    if (state.queue < 0).any() or (state.present < 0).any():
        raise ValueError("queue and present cannot be negative")
    if state.present.sum() + len(state.in_transit) != config.num_robots:
        raise ValueError("robots present + in transit must equal num_robots")
    for destination, arrival in state.in_transit:
        if not 0 <= destination < config.num_zones:
            raise ValueError("in-transit destination is not a real zone")
        if arrival <= state.t:
            raise ValueError("in-transit robot should already have arrived")