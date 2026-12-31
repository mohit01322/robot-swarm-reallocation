import numpy as np
import pytest

from swarm.arrivals import sample_arrivals, shock_rates
from swarm.config import SimConfig
from swarm.controllers import (
    QueueAwareStaffing,
    SquareRootStaffing,
    WithForecast,
    equal_start,
)
from swarm.forecasting import Holt
from swarm.runner import run_episode
from swarm.state import State, initial_state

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

def test_queue_aware_sends_robots_to_a_long_queue():
    manager = QueueAwareStaffing(CONFIG, rates=[3, 1], clear_steps=5)
    state = initial_state(CONFIG, [4, 1])
    state.queue[1] = 50
    assert manager.act(state).tolist() == [[0, 3], [0, 0]]


def test_queue_aware_counts_robots_on_the_way():
    # Target is 2 robots everywhere. 2 are walking to A, so only B is short.
    config = SimConfig(
        num_zones=3, num_robots=6, mu=1, tau=((0, 1, 1), (1, 0, 2), (1, 2, 0))
    )
    state = State(
        t=5,
        queue=np.array([0, 0, 0]),
        present=np.array([0, 1, 3]),
        in_transit=[(0, 6), (0, 6)],
    )
    manager = QueueAwareStaffing(config, rates=[1, 1, 1], clear_steps=5)
    assert manager.act(state).tolist() == [[0, 0, 0], [0, 0, 0], [0, 1, 0]]


def test_queue_aware_only_sends_robots_that_are_present():
    # A: target 1, 1 robot present, 3 more walking to it. B is short.
    manager = QueueAwareStaffing(CONFIG, rates=[1, 3], clear_steps=5)
    state = State(
        t=5,
        queue=np.array([0, 0]),
        present=np.array([1, 1]),
        in_transit=[(0, 6), (0, 6), (0, 7)],
    )
    assert manager.act(state).tolist() == [[0, 1], [0, 0]]


@pytest.mark.parametrize("seed", range(10))
def test_queue_aware_never_breaks_the_simulator_rules(seed):
    config = SimConfig(
        num_zones=3, num_robots=12, mu=1, tau=((0, 1, 3), (1, 0, 2), (3, 2, 0))
    )
    rates = shock_rates(
        200, base=[3, 3, 3], zone=0, shock_rate=8, first_step=50, last_step=80
    )
    arrivals = sample_arrivals(rates, seed)
    manager = QueueAwareStaffing(config, rates=[3, 3, 3], clear_steps=5)
    result = run_episode(manager, config, equal_start(config), arrivals)
    assert result.robots_sent.sum() > 0

def test_with_forecast_notices_a_shock():
    # B jumps from 1 to 4 boxes. Fixed rates never notice, a recent average does.
    arrivals = np.array([[1, 1]] * 5 + [[1, 4]] * 15)
    fixed = SquareRootStaffing(CONFIG, rates=[1, 1])
    recent = WithForecast(
        SquareRootStaffing(CONFIG, rates=[1, 1]),
        Holt(start_level=[1, 1], alpha=0.5, beta=0),
        steps_ahead=1,
    )
    without = run_episode(fixed, CONFIG, [3, 2], arrivals)
    with_it = run_episode(recent, CONFIG, [3, 2], arrivals)
    assert without.robots_sent.sum() == 0  # how many robots does it ever send?
    assert with_it.total_waiting < without.total_waiting


def test_with_forecast_survives_a_forecast_of_zero():
    controller = WithForecast(
        SquareRootStaffing(CONFIG, rates=[1, 1]),
        Holt(start_level=[0, 0], alpha=0.5, beta=0),
        steps_ahead=1,
    )
    assert controller.act(initial_state(CONFIG, [3, 2])).sum() == 0