import numpy as np
import pytest

from swarm.config import SimConfig
from swarm.simulator import step
from swarm.state import State, initial_state

CONFIG = SimConfig(num_zones=2, num_robots=5, mu=1, tau=((0, 2), (2, 0)))


def state_after_step_4():
    return State(
        t=4,
        queue=np.array([5, 0]),
        present=np.array([1, 3]),
        in_transit=[(0, 5)],
    )


def test_step_matches_hand_worked_example():
    one_from_b_to_a = np.array([[0, 0], [1, 0]])
    new, served = step(state_after_step_4(), one_from_b_to_a, np.array([2, 1]), CONFIG)
    assert new.t == 5
    assert new.queue.tolist() == [5, 0]
    assert new.present.tolist() == [2, 2]
    assert new.in_transit == [(0, 7)]
    assert served.tolist() == [2, 1]


def test_step_leaves_the_old_state_unchanged():
    old = state_after_step_4()
    step(old, np.array([[0, 0], [1, 0]]), np.array([2, 1]), CONFIG)
    assert old.t == 4
    assert old.queue.tolist() == [5, 0]
    assert old.present.tolist() == [1, 3]
    assert old.in_transit == [(0, 5)]


def test_sending_more_robots_than_present_is_rejected():
    four_from_b = np.array([[0, 0], [4, 0]])
    with pytest.raises(ValueError, match="more robots than it has"):
        step(initial_state(CONFIG, [2, 3]), four_from_b, np.array([3, 1]), CONFIG)

NO_MOVES = np.array([[0, 0], [0, 0]])


def total_waiting(first_moves):
    """Run the 6-step design-doc example, moving robots only in step 1."""
    state = initial_state(CONFIG, [2, 3])
    total = 0
    for t in range(1, 7):
        moves = first_moves if t == 1 else NO_MOVES
        state, _ = step(state, moves, np.array([3, 1]), CONFIG)
        total += int(state.queue.sum())
    return total


def test_golden_example_doing_nothing():
    assert total_waiting(NO_MOVES) == 21


def test_golden_example_moving_two_robots():
    two_from_b_to_a = np.array([[0, 0], [2, 0]])
    assert total_waiting(two_from_b_to_a) == 5

@pytest.mark.parametrize("seed", range(20))
def test_invariants_hold_for_random_moves(seed):
    rng = np.random.default_rng(seed)
    config = SimConfig(
        num_zones=3, num_robots=12, mu=2, tau=((0, 1, 3), (1, 0, 2), (3, 2, 0))
    )
    state = initial_state(config, [4, 4, 4])
    for _ in range(50):
        moves = np.zeros((3, 3), dtype=int)
        for i in range(3):
            j = (i + rng.integers(1, 3)) % 3  # one of the two other zones
            moves[i, j] = rng.integers(0, state.present[i] + 1)
        arrivals = rng.poisson(5, size=3)
        new, served = step(state, moves, arrivals, config)

        assert new.present.sum() + len(new.in_transit) == 12
        assert new.queue.tolist() == (state.queue + arrivals - served).tolist()
        assert (new.queue >= 0).all() and (new.present >= 0).all()
        assert (served <= config.mu * new.present).all()
        state = new