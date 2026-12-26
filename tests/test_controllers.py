import numpy as np

from swarm.config import SimConfig
from swarm.controllers import SquareRootStaffing
from swarm.runner import run_episode
from swarm.state import initial_state

CONFIG = SimConfig(num_zones=2, num_robots=5, mu=1, tau=((0, 2), (2, 0)))


def test_square_root_staffing_finds_the_golden_move():
    manager = SquareRootStaffing(CONFIG, rates=[3, 1])
    moves = manager.act(initial_state(CONFIG, [2, 3]))
    assert moves.tolist() == [[0, 0], [2, 0]]


def test_square_root_staffing_cuts_golden_waiting():
    arrivals = np.array([[3, 1]] * 6)
    manager = SquareRootStaffing(CONFIG, rates=[3, 1])
    result = run_episode(manager, CONFIG, [2, 3], arrivals)
    assert result.total_waiting == 4


def test_square_root_staffing_ignores_a_long_queue():
    manager = SquareRootStaffing(CONFIG, rates=[3, 1])
    state = initial_state(CONFIG, [4, 1])
    state.queue[1] = 50
    assert manager.act(state).sum() == 0