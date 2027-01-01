import numpy as np
import pytest

from swarm.transfers import plan_transfers

TAU = ((0, 1, 3), (1, 0, 2), (3, 2, 0))  # B is 1 step from A, C is 3 steps


def test_transfers_match_the_hand_solved_puzzle():
    moves = plan_transfers(np.array([0, 2, 4]), np.array([3, 0, 0]), TAU)
    assert moves.tolist() == [[0, 0, 0], [2, 0, 0], [1, 0, 0]]


def test_closest_zone_sends_everything_if_it_can():
    moves = plan_transfers(np.array([0, 3, 4]), np.array([3, 0, 0]), TAU)
    assert moves.tolist() == [[0, 0, 0], [3, 0, 0], [0, 0, 0]]


@pytest.mark.parametrize("seed", range(20))
def test_transfers_never_break_the_rules(seed):
    rng = np.random.default_rng(seed)
    difference = rng.integers(-6, 7, size=5)  # above 0 = spare, below 0 = short
    spare = np.maximum(difference, 0)
    short = np.maximum(-difference, 0)
    tau = rng.integers(1, 6, size=(5, 5))
    np.fill_diagonal(tau, 0)

    moves = plan_transfers(spare, short, tau)
    assert (moves >= 0).all()
    assert (moves.sum(axis=1) <= spare).all()
    assert (moves.sum(axis=0) <= short).all()
    assert moves.sum() == min(spare.sum(), short.sum())

def test_nobody_walks_when_no_zone_is_short():
    moves = plan_transfers(np.array([0, 2, 4]), np.array([0, 0, 0]), TAU)
    assert moves.tolist() == [[0, 0, 0], [0, 0, 0], [0, 0, 0]]