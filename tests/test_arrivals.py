import pytest

from swarm.arrivals import constant_rates, shock_rates


def test_constant_rates_repeat_every_step():
    rates = constant_rates(num_steps=3, base=[3, 1])
    assert rates.tolist() == [[3, 1], [3, 1], [3, 1]]


def test_shock_matches_hand_worked_table():
    rates = shock_rates(
        num_steps=5, base=[1, 1], zone=0, shock_rate=4, first_step=3, last_step=4
    )
    assert rates[:, 0].tolist() == [1, 1, 4, 4, 1]
    assert rates[:, 1].tolist() == [1, 1, 1, 1, 1]


def test_shock_after_the_run_ends_is_rejected():
    with pytest.raises(ValueError, match="inside the run"):
        shock_rates(
            num_steps=5, base=[1, 1], zone=0, shock_rate=4, first_step=4, last_step=6
        )