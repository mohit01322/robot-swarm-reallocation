"""Works out how long each box waited, oldest box served first."""

import numpy as np


def box_waits(arrivals: np.ndarray, served: np.ndarray) -> np.ndarray:
    """Wait of every box, in steps. Both tables are (steps x zones).

    Boxes still waiting at the end count the steps they have waited so far.
    """
    num_steps, num_zones = arrivals.shape
    steps = np.arange(1, num_steps + 1)
    waits = []
    for z in range(num_zones):
        arrived_at = np.repeat(steps, arrivals[:, z])
        served_at = np.repeat(steps, served[:, z])
        unserved = len(arrived_at) - len(served_at)
        served_at = np.append(served_at, [num_steps + 1] * unserved).astype(int)
        waits.append(served_at - arrived_at)
    return np.concatenate(waits)