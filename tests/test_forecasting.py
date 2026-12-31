import numpy as np
import pytest

from swarm.forecasting import Holt, TrueRates


def test_holt_matches_my_paper_example():
    holt = Holt(start_level=[4], alpha=0.5, beta=0.5)
    holt.trend = np.array([2.0])
    holt.update(np.array([4]))
    assert holt.level[0] == 5
    assert holt.trend[0] == 1.5
    holt.update(np.array([6]))
    assert holt.level[0] == 6.25
    assert holt.trend[0] == 1.375
    assert holt.forecast(1)[0] == 7.625


def test_flat_boxes_give_a_flat_forecast():
    holt = Holt(start_level=[3, 1], alpha=0.5, beta=0.5)
    for _ in range(50):
        holt.update(np.array([3, 1]))
    assert holt.forecast(10).tolist() == [3, 1]


def test_forecast_follows_a_straight_line():
    # Boxes 2, 4, 6, ..., 200. The next ones would be 202, 204, 206.
    holt = Holt(start_level=[0], alpha=0.5, beta=0.5)
    for boxes in range(2, 201, 2):
        holt.update(np.array([boxes]))
    assert holt.forecast(3)[0] == pytest.approx(206)


def test_forecast_is_never_negative():
    holt = Holt(start_level=[2], alpha=0.5, beta=0.5)
    holt.trend = np.array([-1.0])
    assert holt.forecast(3)[0] == 0



def test_zones_do_not_affect_each_other():
    both = Holt(start_level=[2, 2], alpha=0.5, beta=0.5)
    alone = Holt(start_level=[2], alpha=0.5, beta=0.5)
    for boxes in [5, 0, 7, 3]:
        both.update(np.array([boxes, 100]))
        alone.update(np.array([boxes]))
    assert both.forecast(2)[0] == alone.forecast(2)[0]


@pytest.mark.parametrize("alpha, beta", [(0, 0.5), (1.5, 0.5), (0.5, -0.1), (0.5, 2)])
def test_bad_alpha_or_beta_is_rejected(alpha, beta):
    with pytest.raises(ValueError):
        Holt(start_level=[1], alpha=alpha, beta=beta)

def test_true_rates_tells_the_rate_h_steps_from_now():
    # The true rate is 1 in step 1, 2 in step 2 and 3 in step 3.
    cheat = TrueRates(np.array([[1], [2], [3]]))
    assert cheat.forecast(1)[0] == 1  # nothing happened yet: next is step 1
    cheat.update(np.array([0]))  # step 1 is over
    assert cheat.forecast(1)[0] == 2 # so which step is next, and what is its rate?
    assert cheat.forecast(9)[0] == 3  # after the end, repeat the last row