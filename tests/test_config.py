from dataclasses import FrozenInstanceError

import pytest

from swarm.config import SimConfig

TAU = ((0, 2), (2, 0))


def test_valid_config_keeps_its_values():
    config = SimConfig(num_zones=2, num_robots=5, mu=1, tau=TAU)
    assert config.num_robots == 5
    assert config.tau[0][1] == 2


def test_config_cannot_be_changed():
    config = SimConfig(num_zones=2, num_robots=5, mu=1, tau=TAU)
    with pytest.raises(FrozenInstanceError):
        config.num_robots = 6


def test_zero_robots_is_rejected():
    with pytest.raises(ValueError, match="num_robots"):
        SimConfig(num_zones=2, num_robots=0, mu=1, tau=TAU)


def test_zero_mu_is_rejected():
    with pytest.raises(ValueError, match="mu"):
        SimConfig(num_zones=2, num_robots=5, mu=0, tau=TAU)


def test_tau_with_missing_row_is_rejected():
    with pytest.raises(ValueError, match="one row per zone"):
        SimConfig(num_zones=2, num_robots=5, mu=1, tau=((0, 2),))


def test_zero_walking_time_between_zones_is_rejected():
    with pytest.raises(ValueError, match="between two zones"):
        SimConfig(num_zones=2, num_robots=5, mu=1, tau=((0, 0), (2, 0)))

def test_zero_zones_is_rejected():
    with pytest.raises(ValueError,match="num_zones"):
         SimConfig(num_zones=0, num_robots=5, mu=1, tau=TAU)