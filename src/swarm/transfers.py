"""Small LP: move spare robots to short zones with the least walking."""

import numpy as np
from scipy.optimize import linprog


def plan_transfers(spare: np.ndarray, short: np.ndarray, tau) -> np.ndarray:
    """Return moves[i][j] = robots to send from zone i to zone j.

    A zone is never spare and short at once, so no robot moves to its own zone.
    """
    num_zones = len(spare)
    if spare.sum() == 0 or short.sum() == 0:  # nobody has to walk, skip the solver
        return np.zeros((num_zones, num_zones), dtype=int)

    rules, limits = [], []
    for z in range(num_zones):
        sent = np.zeros((num_zones, num_zones))
        sent[z, :] = 1  # row z: everything zone z sends
        rules.append(sent.flatten())
        limits.append(spare[z])

        received = np.zeros((num_zones, num_zones))
        received[:, z] = 1  # column z: everything zone z receives
        rules.append(received.flatten())
        limits.append(short[z])

    result = linprog(
        c=np.array(tau).flatten(),  # walking cost of each pair
        A_ub=np.array(rules),  # each rule's sum must stay
        b_ub=limits,  # at or below its limit
        A_eq=np.ones((1, num_zones * num_zones)),  # all moves together
        b_eq=[min(spare.sum(), short.sum())],  # move as many as possible
        method="highs-ds",
    )
    if not result.success:
        raise RuntimeError(f"transfer LP failed: {result.message}")
    return np.rint(result.x).astype(int).reshape(num_zones, num_zones)

