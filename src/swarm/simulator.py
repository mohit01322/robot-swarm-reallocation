"""Moves the warehouse forward by one step."""

import numpy as np

from swarm.config import SimConfig
from swarm.state import State, check_state


def check_moves(moves: np.ndarray, present: np.ndarray) -> None:
    """Raise ValueError if a controller asks for an impossible move."""
    num_zones = len(present)
    if moves.shape != (num_zones, num_zones):
        raise ValueError("moves needs one row and one column per zone")
    if (moves < 0).any():
        raise ValueError("moves cannot be negative")
    if moves.diagonal().any():
        raise ValueError("robots cannot move from a zone to itself")
    if (moves.sum(axis=1) > present).any():
        raise ValueError("a zone cannot send more robots than it has")


def step(
    state: State, moves: np.ndarray, arrivals: np.ndarray, config: SimConfig
) -> tuple[State, np.ndarray]:
    """Run one step. Returns the new state and the boxes served per zone."""
    check_moves(moves, state.present)
    t = state.t + 1

    # 1. Leave: robots walk out of their zone and join in_transit.
    present = state.present - moves.sum(axis=1)
    walking = list(state.in_transit)
    for i in range(config.num_zones):
        for j in range(config.num_zones):
            walking += [(j, t + config.tau[i][j])] * int(moves[i, j])

    # 2. Arrive: walkers due at step t join their destination zone.
    still_walking = []
    for destination, arrival in walking:
        if arrival == t:
            present[destination] += 1
        else:
            still_walking.append((destination, arrival))

    # 3. Boxes arrive.  4. Serve.  5. Record what is left.
    queue = state.queue + arrivals
    served = np.minimum(queue, config.mu * present)
    new_state = State(t, queue - served, present, still_walking, arrivals.copy())
    check_state(new_state, config)
    return new_state, served