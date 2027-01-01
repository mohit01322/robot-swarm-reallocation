import pytest

from swarm.arrivals import (
    add_shock,
    constant_rates,
    drift_rates,
    sample_arrivals,
    shock_rates,
)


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

def test_drift_slides_from_start_to_end():
    rates = drift_rates(num_steps=5, start=[1, 5], end=[5, 1])
    assert rates[:, 0].tolist() == [1, 2, 3, 4, 5]
    assert rates[:, 1].tolist() == [5, 4, 3, 2, 1]


def test_same_seed_gives_identical_boxes():
    rates = constant_rates(num_steps=50, base=[3, 1])
    first = sample_arrivals(rates, seed=42)
    second = sample_arrivals(rates, seed=42)
    assert first.tolist() == second.tolist()


def test_different_seeds_give_different_boxes():
    rates = constant_rates(num_steps=50, base=[3, 1])
    first = sample_arrivals(rates, seed=42)
    second = sample_arrivals(rates, seed=43)
    assert first.tolist() != second.tolist()


def test_long_run_average_is_close_to_the_rate():
    rates = constant_rates(num_steps=10_000, base=[3, 1])
    averages = sample_arrivals(rates, seed=42).mean(axis=0)
    assert averages.tolist() == pytest.approx([3, 1], abs=0.1)


def test_shock_in_missing_zone_is_rejected():
    with pytest.raises(ValueError, match="not a real zone"):
        shock_rates(
            num_steps=5, base=[1, 1], zone=2, shock_rate=4, first_step=3, last_step=4
        )

def test_shock_on_top_of_a_drift():
    drift = drift_rates(num_steps=5, start=[1, 5], end=[5, 1])
    both = add_shock(drift, zone=1, shock_rate=9, first_step=2, last_step=3)
    assert both[:, 0].tolist() == [1, 2, 3, 4, 5]
    assert both[:, 1].tolist() == [5,9 ,9 ,2 ,1 ]
    assert drift[:, 1].tolist() == [5, 4, 3, 2, 1]  # the original is untouched