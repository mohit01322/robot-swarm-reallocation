import numpy as np
import pytest

from swarm.config import SimConfig
from swarm.mpc_plan import plan_moves
from swarm.simulator import step
from swarm.state import initial_state

TAU = ((0, 2), (2, 0))  # A and B are 2 steps apart


def plan_example(horizon, walk_price=0.1, coming=None):
    """The 21 -> 4 example: A has 2 robots, B has 3, boxes are 3 and 1."""
    if coming is None:
        coming = np.zeros((horizon, 2))
    boxes = np.tile([3, 1], (horizon, 1))
    return plan_moves([0, 0], [2, 3], coming, boxes, 1, TAU, walk_price)


@pytest.mark.parametrize("horizon, sent", [(1, 0), (2, 0), (3, 2), (4, 2)])
def test_helps_only_if_it_can_see_past_the_walk(horizon, sent):
    plan = plan_example(horizon)
    assert plan.moves[0] == pytest.approx(np.array([[0, 0], [sent, 0]]))


def test_nobody_walks_if_walking_is_too_expensive():
    plan = plan_example(horizon=3, walk_price=0.6)  # 2 steps cost 1.2
    assert plan.moves.sum() == pytest.approx(0)


def test_counts_robots_that_are_already_walking():
    coming = np.zeros((3, 2))
    coming[2, 0] = 3  # 3 robots reach A at step 3
    plan = plan_example(horizon=3, coming=coming)
    assert plan.moves.sum() == pytest.approx(0)

def test_plan_matches_the_real_simulator():
    tau = ((0, 3), (1, 0))  # A to B is 3 steps, B to A is only 1
    config = SimConfig(num_zones=2, num_robots=5, mu=2, tau=tau)
    state = initial_state(config, [2, 3])
    boxes = np.tile([6, 2], (5, 1))
    plan = plan_moves([0, 0], [2, 3], np.zeros((5, 2)), boxes, 2, tau, 0.1)
    assert plan.moves.sum() > 0  # somebody really moves
    for k in range(5):
        moves = np.rint(plan.moves[k]).astype(int)
        state, served = step(state, moves, boxes[k], config)
        assert plan.queue[k] == pytest.approx(state.queue)
        assert plan.present[k] == pytest.approx(state.present)
        assert plan.served[k] == pytest.approx(served)


@pytest.mark.parametrize("seed", range(20))
def test_plan_never_breaks_the_rules(seed):
    rng = np.random.default_rng(seed)
    horizon, zones, mu, tiny = 5, 4, 2, 1e-6
    queue = rng.integers(0, 10, size=zones)
    present = rng.integers(0, 5, size=zones)
    coming = rng.integers(0, 2, size=(horizon, zones))
    boxes = rng.uniform(0, 6, size=(horizon, zones))
    tau = rng.integers(1, 5, size=(zones, zones))
    np.fill_diagonal(tau, 0)

    plan = plan_moves(queue, present, coming, boxes, mu, tau, 0.1)
    for part in (plan.moves, plan.served, plan.queue, plan.present):
        assert (part >= -tiny).all()
    assert (plan.served <= mu * plan.present + tiny).all()
    before = np.vstack([present, plan.present[:-1]])
    assert (plan.moves.sum(axis=2) <= before + tiny).all()

    # No box appears or disappears.
    assert queue.sum() + boxes.sum() == pytest.approx(
        plan.served.sum() + plan.queue[-1].sum()
    )
    # No robot appears or disappears.
    still_walking = sum(
        plan.moves[k, i, j]
        for k in range(horizon)
        for i in range(zones)
        for j in range(zones)
        if k + tau[i][j] >= horizon
    )
    assert present.sum() + coming.sum() == pytest.approx(
        plan.present[-1].sum() + still_walking
    )