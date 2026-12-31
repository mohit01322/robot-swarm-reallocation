import numpy as np
import pytest

from swarm.comparison import compare


def test_compare_matches_our_paper_example():
    queue_aware = np.array([100, 300, 150, 200, 250])
    mpc = np.array([90, 280, 155, 180, 235])
    result = compare(queue_aware, mpc)
    assert result.saving == 12
    assert (result.wins, result.losses, result.ties) == (4, 1, 0)
    assert result.low == pytest.approx(-0.9, abs=0.1)
    assert result.high == pytest.approx(24.9, abs=0.1)


def test_a_controller_ties_with_itself():
    waits = np.array([3.0, 5.0, 4.0])
    result = compare(waits, waits)
    assert (result.saving, result.low, result.high) == (0, 0, 0)
    assert result.ties == 3


def test_different_numbers_of_seeds_are_rejected():
    with pytest.raises(ValueError):
        compare(np.array([1, 2, 3]), np.array([1, 2]))