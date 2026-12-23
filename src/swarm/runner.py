"""Runs one controller for a whole episode and records what happened."""

from dataclasses import dataclass

import numpy as np

from swarm.config import SimConfig
from swarm.simulator import step
from swarm.state import initial_state


@dataclass
class EpisodeResult:
    """One row per step (row 0 = step 1), one column per zone."""

    queues: np.ndarray  # boxes left over at the end of the step
    served: np.ndarray  # boxes cleared in the step
    robots_sent: np.ndarray  # robots that left the zone in the step

    @property
    def total_waiting(self) -> int:
        """Total cost in box-steps: every leftover queue added up."""
        return int(self.queues.sum())


def run_episode(
    controller, config: SimConfig, start: list[int], arrivals: np.ndarray
) -> EpisodeResult:
    """Run one step per row of arrivals. The controller never sees arrivals."""
    if arrivals.ndim != 2 or arrivals.shape[1] != config.num_zones:
        raise ValueError("arrivals needs one row per step and one column per zone")
    state = initial_state(config, start)
    queues = np.zeros(arrivals.shape, dtype=int)
    served = np.zeros(arrivals.shape, dtype=int)
    robots_sent = np.zeros(arrivals.shape, dtype=int)

    for row, boxes in enumerate(arrivals):
        moves = controller.act(state)
        state, served[row] = step(state, moves, boxes, config)
        queues[row] = state.queue
        robots_sent[row] = moves.sum(axis=1)

    return EpisodeResult(queues, served, robots_sent)