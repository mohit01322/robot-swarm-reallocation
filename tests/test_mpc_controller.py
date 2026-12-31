import numpy as np
import pytest

from swarm.arrivals import sample_arrivals, shock_rates
from swarm.config import SimConfig
from swarm.forecasting import Holt, HoltWithCusum
from swarm.mpc_controller import MPC, robots_coming
from swarm.runner import run_episode
from swarm.simulator import step
from swarm.state import State, initial_state

TWO_ZONES = SimConfig(num_zones=2, num_robots=5, mu=1, tau=((0, 2), (2, 0)))


class KnownAverages:
    """A pretend forecaster that is told the true averages. Only for tests."""

    def __init__(self, rates):
        self.rates = np.array(rates, dtype=float)

    def update(self, boxes):
        pass

    def forecast(self, h):
        return self.rates


def test_walking_robots_land_in_the_right_plan_step():
    # Step 4 has just finished. One robot reaches zone A (0) at step 6.
    state = State(
        t=4, queue=np.array([0, 0]), present=np.array([2, 2]), in_transit=[(0, 6)]
    )
    coming = robots_coming(state, horizon=3, num_zones=2)
    assert coming[1, 0] == 1  # row = arrival - t - 1
    assert coming.sum() == 1  # robots walking in total


def test_golden_21_to_4():
    controller = MPC(TWO_ZONES, KnownAverages([3, 1]), horizon=3, walk_price=0.1)
    arrivals = np.array([[3, 1]] * 6)
    result = run_episode(controller, TWO_ZONES, [2, 3], arrivals)
    assert result.total_waiting == 4

THREE_ZONES = SimConfig(
    num_zones=3, num_robots=6, mu=1, tau=((0, 2, 2), (2, 0, 2), (2, 2, 0))
)


def test_two_small_helpers_do_not_freeze():
    # B and C can each spare only 0.9 of a robot. Rounding down sends nobody.
    controller = MPC(
        THREE_ZONES, KnownAverages([3, 1.1, 1.1]), horizon=4, walk_price=0.1
    )
    arrivals = np.array([[3, 1, 1]] * 20)
    result = run_episode(controller, THREE_ZONES, [2, 2, 2], arrivals)
    assert result.robots_sent.sum() > 0
    assert result.queues[-1, 0] == 0  # A's queue is gone at the end



def test_forecaster_never_sees_the_future():
    seen = []

    class Spy(KnownAverages):
        def update(self, boxes):
            seen.append(boxes.tolist())  # write down what the controller was shown

    controller = MPC(TWO_ZONES, Spy([3, 1]), horizon=3, walk_price=0.1)
    arrivals = np.array([[3, 1], [4, 0], [2, 2]])
    run_episode(controller, TWO_ZONES, [2, 3], arrivals)
    assert seen == [[3, 1], [4, 0]]  # step 3's boxes come after the last decision


def test_horizon_must_be_longer_than_the_walk():
    # The walk takes 2 steps, so looking only 2 steps ahead must be refused.
    with pytest.raises(ValueError):
        MPC(TWO_ZONES, KnownAverages([3, 1]), horizon= 2, walk_price=0.1)


@pytest.mark.parametrize("seed", range(5))
def test_random_runs_never_break_the_simulator(seed):
    rates = shock_rates(50, [1, 1, 1], 0, 4, 15, 30)  # zone A jumps to 4 boxes
    arrivals = sample_arrivals(rates, seed)
    forecaster = HoltWithCusum(Holt([1, 1, 1], alpha=0.3, beta=0.1), 1, 10)
    controller = MPC(THREE_ZONES, forecaster, horizon=4, walk_price=0.1)
    state = initial_state(THREE_ZONES, [2, 2, 2])
    for boxes in arrivals:  # step() raises an error if any rule is broken
        before = state.queue
        state, served = step(state, controller.act(state), boxes, THREE_ZONES)
        assert (state.queue == before + boxes - served).all()