"""Plans robot moves for the next few steps with one LP. See docs/mpc.md."""

from dataclasses import dataclass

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

def limit_rows(queue, present, boxes, mu):
    """The three "at most" rules. Returns the rows and their right sides."""
    horizon, num_zones = boxes.shape
    rows, right = [], []
    for k in range(horizon):
        for z in range(num_zones):
            # Served <= boxes that are there.
            row = empty_plan(horizon, num_zones)
            row.served[k, z] = 1
            known = boxes[k, z]
            if k == 0:
                known += queue[z]  # waiting now: a known number
            else:
                row.queue[k - 1, z] = -1  # picked by the solver
            rows.append(flatten(row))
            right.append(known)

            # Served <= boxes the robots can clear.
            row = empty_plan(horizon, num_zones)
            row.served[k, z] = 1
            row.present[k, z] = -mu
            rows.append(flatten(row))
            right.append(0)

            # Sent <= robots that were there before this step.
            row = empty_plan(horizon, num_zones)
            row.moves[k, z, :] = 1
            known = 0
            if k == 0:
                known += present[z]
            else:
                row.present[k - 1, z] = -1
            rows.append(flatten(row))
            right.append(known)
    return np.array(rows), np.array(right)

def diary_rows(queue, present, coming, boxes, tau):
    """The two "exactly equal" rules. Returns the rows and their right sides."""
    horizon, num_zones = boxes.shape
    rows, right = [], []
    for k in range(horizon):
        for z in range(num_zones):
            # Boxes: left over + served - left over before = new boxes.
            row = empty_plan(horizon, num_zones)
            row.queue[k, z] = 1
            row.served[k, z] = 1
            known = boxes[k, z]
            if k == 0:
                known += queue[z]  # waiting now: a known number
            else:
                row.queue[k - 1, z] = -1  # picked by the solver
            rows.append(flatten(row))
            right.append(known)

            # Robots: now - before + sent - arrived = robots already walking here.
            row = empty_plan(horizon, num_zones)
            row.present[k, z] = 1
            known = coming[k, z]
            if k == 0:
                known += present[z]
            else:
                row.present[k - 1, z] = -1
            row.moves[k, z, :] = 1
            for i in range(num_zones):
                left_at = k - tau[i][z]
                if i != z and left_at >= 0:
                    row.moves[left_at, i, z] = -1
            rows.append(flatten(row))
            right.append(known)
    return np.array(rows), np.array(right)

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

    A_ub, b_ub = limit_rows(queue, present, boxes, mu)
    A_eq, b_eq = diary_rows(queue, present, coming, boxes, tau)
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