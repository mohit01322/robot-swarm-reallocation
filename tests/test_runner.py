import numpy as np
import pytest

from swarm.arrivals import sample_arrivals, shock_rates
from swarm.config import SimConfig
from swarm.controllers import EqualSplit, equal_start
from swarm.runner import run_episode
from swarm.waits import box_waits

CONFIG = SimConfig(num_zones=2, num_robots=5, mu=1, tau=((0, 2), (2, 0)))
ONE_ZONE = SimConfig(num_zones=1, num_robots=1, mu=1, tau=((0,),))


def test_equal_start_shares_robots_evenly():
    assert equal_start(CONFIG) == [3, 2]


def test_equal_split_matches_the_golden_example():
    arrivals = np.array([[3, 1]] * 6)
    result = run_episode(EqualSplit(), CONFIG, [2, 3], arrivals)
    assert result.queues[:, 0].tolist() == [1, 2, 3, 4, 5, 6]
    assert result.total_waiting == 21
    assert result.robots_sent.sum() == 0


def test_box_waits_match_the_hand_worked_example():
    arrivals = np.array([[2], [2], [0], [0]])
    result = run_episode(EqualSplit(), ONE_ZONE, [1], arrivals)
    assert result.queues[:, 0].tolist() == [1,2,1,0]
    assert box_waits(arrivals, result.served).tolist() == [0,1,1,2]

def test_arrivals_with_a_missing_zone_are_rejected():
    with pytest.raises(ValueError, match="one column per zone"):
        run_episode(EqualSplit(), CONFIG, [2, 3], np.array([[3], [3]]))


class RandomMoves:
    """Test helper: each zone sends a random number of robots to the next zone."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, state):
        moves = np.zeros((3, 3), dtype=int)
        for i in range(3):
            moves[i, (i + 1) % 3] = self.rng.integers(0, state.present[i] + 1)
        return moves


@pytest.mark.parametrize("seed", range(10))
def test_both_ways_of_counting_waiting_agree(seed):
    config = SimConfig(
        num_zones=3, num_robots=12, mu=1, tau=((0, 1, 3), (1, 0, 2), (3, 2, 0))
    )
    rates = shock_rates(
        200, base=[3, 3, 3], zone=0, shock_rate=8, first_step=50, last_step=80
    )
    arrivals = sample_arrivals(rates, seed)
    for controller in [EqualSplit(), RandomMoves(seed)]:
        result = run_episode(controller, config, equal_start(config), arrivals)
        waits = box_waits(arrivals, result.served)
        assert len(waits) == arrivals.sum()
        assert (waits >= 0).all()
        assert waits.sum() == result.total_waiting