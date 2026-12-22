import pytest

from swarm.config import SimConfig
from swarm.state import check_state, initial_state

CONFIG = SimConfig(num_zones=2, num_robots=5, mu=1, tau=((0, 2), (2, 0)))


def test_initial_state_is_empty_and_valid():
    state = initial_state(CONFIG, present=[2, 3])
    assert state.t == 0
    assert state.queue.tolist() == [0, 0]
    assert state.present.tolist() == [2, 3]
    assert state.in_transit == []


def test_initial_state_with_wrong_robot_total_is_rejected():
    with pytest.raises(ValueError, match="must equal num_robots"):
        initial_state(CONFIG, present=[2, 2])


def test_walking_robots_count_towards_the_total():
    state = initial_state(CONFIG, present=[2, 3])
    state.t = 1
    state.present[1] = 1
    state.in_transit = [(0, 3), (0, 3)]
    check_state(state, CONFIG)


def test_lost_robot_is_caught():
    state = initial_state(CONFIG, present=[2, 3])
    state.present[1] = 1
    state.in_transit = [(0, 3)]
    with pytest.raises(ValueError, match="must equal num_robots"):
        check_state(state, CONFIG)


def test_negative_queue_is_caught():
    state = initial_state(CONFIG, present=[2, 3])
    state.queue[0] = -1
    with pytest.raises(ValueError, match="negative"):
        check_state(state, CONFIG)


def test_late_robot_is_caught():
    state = initial_state(CONFIG, present=[2, 3])
    state.t = 3
    state.present[1] = 2
    state.in_transit = [(0, 3)]
    with pytest.raises(ValueError, match="already have arrived"):
        check_state(state, CONFIG)
        