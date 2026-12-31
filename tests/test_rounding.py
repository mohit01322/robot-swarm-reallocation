import numpy as np

from swarm.rounding import round_moves


def test_biggest_decimals_get_the_robots():
    moves = np.zeros((4, 4))  # zones A, B, C, D = 0, 1, 2, 3
    moves[1, 0] = 0.9  # B to A
    moves[2, 0] = 0.5  # C to A
    moves[3, 0] = 0.4  # D to A
    whole = round_moves(moves, present=np.array([2, 2, 2, 2]))
    assert whole[1, 0] == 1
    assert whole[2, 0] == 1
    assert whole[3, 0] == 0


def test_zone_with_one_robot_sends_only_one():
    moves = np.zeros((4, 4))
    moves[1, 0] = 0.5  # B to A
    moves[1, 2] = 0.5  # B to C
    moves[3, 0] = 0.5  # D to A
    whole = round_moves(moves, present=np.array([2, 1, 2, 2]))
    assert whole[1].sum() == 1  # everything B sends
    assert whole[3, 0] == 1


def test_random_plans_never_send_too_many():
    rng = np.random.default_rng(0)
    for _ in range(200):
        present = rng.integers(0, 5, size=4)
        moves = rng.random((4, 4)) * (1 - np.eye(4))  # nobody to their own zone
        moves *= (present / moves.sum(axis=1))[:, None]  # each zone sends all it has
        moves *= rng.random((4, 1))  # now a random part of that
        whole = round_moves(moves, present)
        assert (whole >= 0).all()
        assert (whole.sum(axis=1) <= present).all()
        assert not whole.diagonal().any()