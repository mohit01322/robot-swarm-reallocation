"""The MPC controller: predict, plan, do only the first step, plan again."""

import numpy as np

from swarm.config import SimConfig
from swarm.mpc_plan import plan_moves
from swarm.rounding import round_moves
from swarm.state import State


def robots_coming(state: State, horizon: int, num_zones: int) -> np.ndarray:
    """coming[k][z] = robots already walking that reach zone z in plan step k + 1."""
    coming = np.zeros((horizon, num_zones), dtype=int)
    for destination, arrival in state.in_transit:
        coming[arrival - state.t - 1, destination] += 1
    return coming


class MPC:
    """Looks a few steps ahead. Use a new one, with a new forecaster, per episode."""

    def __init__(self, config: SimConfig, forecaster, horizon: int, walk_price: float):
        longest_walk = max(max(row) for row in config.tau)
        if horizon <= longest_walk:
            raise ValueError("horizon must be longer than the longest walk")
        self.config = config
        self.forecaster = forecaster  # anything with update() and forecast(h)
        self.horizon = horizon
        self.walk_price = walk_price

    def act(self, state: State) -> np.ndarray:
        # 1. Predict.
        if state.arrived is not None:
            self.forecaster.update(state.arrived)
        boxes = np.array(
            [self.forecaster.forecast(h) for h in range(1, self.horizon + 1)]
        )
        # 2. Plan.
        coming = robots_coming(state, self.horizon, self.config.num_zones)
        plan = plan_moves(
            state.queue, state.present, coming, boxes,
            self.config.mu, self.config.tau, self.walk_price,
        )
        # 3. Do only the first step, in whole robots.
        return round_moves(plan.moves[0], state.present)