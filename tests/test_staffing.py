import numpy as np
import pytest

from swarm.staffing import robots_needed, share_robots


def test_robots_needed_matches_the_hand_answers():
    assert robots_needed(np.array([1, 4, 9])).tolist() == [2, 6, 12]


def test_share_robots_matches_the_hand_answer():
    assert share_robots(np.array([2, 12]), 12).tolist() == [2, 10]

def test_share_robots_with_three_zones():
    assert share_robots(np.array([2.5,3.2,4.3]),10).tolist() == [3,3,4]


@pytest.mark.parametrize("seed", range(20))
def test_shares_always_add_up_to_all_robots(seed):
    rng = np.random.default_rng(seed)
    need = rng.uniform(0, 10, size=5)
    num_robots = int(rng.integers(1, 50))
    robots = share_robots(need, num_robots)
    assert robots.sum() == num_robots
    assert (robots >= 0).all()


def test_all_zero_need_is_rejected():
    with pytest.raises(ValueError, match="at least one zone above 0"):
        share_robots(np.array([0, 0]), 12)


def test_a_bigger_margin_asks_for_more_robots():
    assert robots_needed(np.array([1, 4, 9]), margin=2).tolist() == [3,8,15]