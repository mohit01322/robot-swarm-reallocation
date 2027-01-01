"""Plans robot moves for the next few steps with one LP. See docs/mpc.md."""

from dataclasses import dataclass

from functools import lru_cache
import numpy as np
from scipy.optimize import linprog


@dataclass
class Plan:
    """What the LP picked. Index 0 is step 1 of the plan."""

    moves: np.ndarray  # moves[k][i][j] = robots leaving zone i for zone j
    served: np.ndarray  # served[k][z] = boxes served
    queue: np.ndarray  # queue[k][z] = boxes left over
    present: np.ndarray  # present[k][z] = robots standing in the zone


def empty_plan(horizon: int, num_zones: int) -> Plan:
    """A blank form: one place, set to 0, for every number the LP picks."""
    return Plan(
        moves=np.zeros((horizon, num_zones, num_zones)),
        served=np.zeros((horizon, num_zones)),
        queue=np.zeros((horizon, num_zones)),
        present=np.zeros((horizon, num_zones)),
    )


def flatten(plan: Plan) -> np.ndarray:
    """Lay the form out as one long row, the way linprog reads it."""
    parts = [plan.moves, plan.served, plan.queue, plan.present]
    return np.concatenate([part.flatten() for part in parts])

def limit_rows(horizon, num_zones, mu):
    """The three "at most" rules, one row each. Right sides are not here."""
    rows = []
    for k in range(horizon):
        for z in range(num_zones):
            # Served <= boxes that are there.
            row = empty_plan(horizon, num_zones)
            row.served[k, z] = 1
            if k > 0:
                row.queue[k - 1, z] = -1  # picked by the solver
            rows.append(flatten(row))

            # Served <= boxes the robots can clear.
            row = empty_plan(horizon, num_zones)
            row.served[k, z] = 1
            row.present[k, z] = -mu
            rows.append(flatten(row))

            # Sent <= robots that were there before this step.
            row = empty_plan(horizon, num_zones)
            row.moves[k, z, :] = 1
            if k > 0:
                row.present[k - 1, z] = -1
            rows.append(flatten(row))
    return np.array(rows)


def diary_rows(horizon, num_zones, tau):
    """The two "exactly equal" rules, one row each. Right sides are not here."""
    rows = []
    for k in range(horizon):
        for z in range(num_zones):
            # Boxes: left over + served - left over before = new boxes.
            row = empty_plan(horizon, num_zones)
            row.queue[k, z] = 1
            row.served[k, z] = 1
            if k > 0:
                row.queue[k - 1, z] = -1  # picked by the solver
            rows.append(flatten(row))

            # Robots: now - before + sent - arrived = robots already walking here.
            row = empty_plan(horizon, num_zones)
            row.present[k, z] = 1
            if k > 0:
                row.present[k - 1, z] = -1
            row.moves[k, z, :] = 1
            for i in range(num_zones):
                left_at = k - tau[i][z]
                if i != z and left_at >= 0:
                    row.moves[left_at, i, z] = -1
            rows.append(flatten(row))
    return np.array(rows)


@lru_cache
def all_rows(horizon, num_zones, mu, tau):
    """Build the rows once. The same warehouse gets the same rows back."""
    return limit_rows(horizon, num_zones, mu), diary_rows(horizon, num_zones, tau)


def right_sides(queue, present, coming, boxes):
    """The known numbers. These do change at every step."""
    new_boxes = np.array(boxes, dtype=float)
    new_boxes[0] += queue  # waiting now
    robots_before = np.zeros_like(new_boxes)
    robots_before[0] = present
    nothing = np.zeros_like(new_boxes)
    # The last axis puts the rules in the same order as the rows above.
    limits = np.stack([new_boxes, nothing, robots_before], axis=2).flatten()
    diaries = np.stack([new_boxes, coming + robots_before], axis=2).flatten()
    return limits, diaries



def plan_moves(queue, present, coming, boxes, mu, tau, walk_price) -> Plan:
    """Find the cheapest plan for the next len(boxes) steps."""
    horizon, num_zones = boxes.shape
    prices = empty_plan(horizon, num_zones)
    prices.queue[:] = 1  # one box waiting for one step
    prices.moves[:] = walk_price * np.array(tau)

    most = empty_plan(horizon, num_zones)  # the largest value allowed
    for part in (most.moves, most.served, most.queue, most.present):
        part[:] = np.inf
    for z in range(num_zones):
        most.moves[:, z, z] = 0  # nobody moves to their own zone

    tau = tuple(tuple(row) for row in tau)  # the cache needs tuples
    A_ub, A_eq = all_rows(horizon, num_zones, mu, tau)
    b_ub, b_eq = right_sides(queue, present, coming, boxes)
    result = linprog(
        c=flatten(prices), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
        bounds=[(0, top) for top in flatten(most)], method="highs-ds",
    )
    if not result.success:
        raise RuntimeError(f"MPC LP failed: {result.message}")

    moves_end = horizon * num_zones * num_zones
    served, left, robots = result.x[moves_end:].reshape(3, horizon, num_zones)
    moves = result.x[:moves_end].reshape(horizon, num_zones, num_zones)
    return Plan(moves, served, left, robots)