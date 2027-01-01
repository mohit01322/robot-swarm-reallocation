import numpy as np

from swarm import experiment as ex
from swarm.scenario_file import build_scenario, load_config


def test_shock_file_is_the_shock_from_the_evaluation():
    made = build_scenario(load_config("configs/shock.toml"))
    shock = ex.SCENARIOS[1]
    assert np.allclose(made.rates, shock.rates)
    assert (made.first_step, made.last_step) == (shock.first_step, shock.last_step)

def test_long_file_makes_50_000_steps():
    made = build_scenario(load_config("configs/long.toml"))
    shock_and_drift = ex.SCENARIOS[3].rates
    assert made.rates.shape == (50_000, 4)
    assert np.allclose(made.rates[:200], shock_and_drift)
    assert np.allclose(made.rates[200:400], ex.DRIFT[::-1])  # slides back
    assert np.array_equal(made.rates[:400], made.rates[-400:])  # last round
    assert (made.first_step, made.last_step) == (1, 50_000)  # every box counts