"""Tests for the CUSUM guard."""

import numpy as np
import pytest

from swarm.forecasting import Cusum, Holt, HoltWithCusum


def make_guard():
    return Cusum(normal=2, slack=1, threshold=5)


def test_matches_paper_example():
    guard = make_guard()
    alarms = [guard.update(boxes) for boxes in [3, 1, 4, 2, 3, 5, 4, 6]]
    assert alarms == [False] * 7 + [True]  # only step 8 rings
    assert guard.normal == 5  # the average of 5, 4, 6


def test_worry_after_each_step():
    guard = make_guard()
    worry = []
    for boxes in [3, 1, 4, 2, 3, 5, 4]:
        guard.update(boxes)
        worry.append(guard.high)
    assert worry == [0, 0, 1, 0, 0, 2, 3]


def test_flat_demand_never_rings():
    guard = make_guard()
    assert not any(guard.update(2) for _ in range(1000))


def test_notices_a_drop():
    guard = Cusum(normal=5, slack=1, threshold=5)
    alarms = [guard.update(boxes) for boxes in [2, 1, 3]]
    assert alarms == [False, False, True]
    assert guard.normal == 2  # the average of 2, 1, 3


def test_worry_is_zero_after_an_alarm():
    guard = make_guard()
    assert guard.update(20)
    assert guard.high == 0 and guard.low == 0


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        Cusum(normal=2, slack=-1, threshold=5)
    with pytest.raises(ValueError):
        Cusum(normal=2, slack=1, threshold=0)

def make_forecaster():
    holt = Holt(start_level=[2, 2], alpha=0.2, beta=0.1)
    return HoltWithCusum(holt, slack=1, threshold=5)


def test_only_the_zone_that_jumped_restarts():
    forecaster = make_forecaster()
    for boxes in [[5, 2], [4, 2], [6, 2]]:  # zone 0 jumps, zone 1 stays calm
        alarms = forecaster.update(np.array(boxes))
    assert alarms == [True, False]
    assert forecaster.forecast(1).tolist() == [5, 2]


def test_same_as_holt_when_nothing_jumps():
    plain = Holt(start_level=[2, 2], alpha=0.2, beta=0.1)
    forecaster = make_forecaster()
    for boxes in [[2, 3], [3, 1], [1, 2], [2, 2]]:
        plain.update(np.array(boxes))
        forecaster.update(np.array(boxes))
    assert forecaster.forecast(3).tolist() == plain.forecast(3).tolist()