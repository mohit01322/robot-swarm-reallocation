"""Turn a config file into a situation the simulator can run."""

import tomllib
from pathlib import Path

import numpy as np

from swarm.arrivals import add_shock, drift_rates
from swarm.evaluation import Scenario


def load_config(path) -> dict:
    """Read a TOML file. We get a normal Python dictionary."""
    return tomllib.loads(Path(path).read_text())


def build_scenario(config: dict) -> Scenario:
    """Build the rates table (steps x zones) that the config describes."""
    demand = config["demand"]
    rates = drift_rates(demand["steps"], demand["start"], demand["end"])
    if "shock" in config:
        rates = add_shock(rates, **config["shock"])
    if demand.get("and_back", False):  # then slide back, without a shock
        back = drift_rates(demand["steps"], demand["end"], demand["start"])
        rates = np.vstack([rates, back])
    rates = np.tile(rates, (config.get("repeat", 1), 1))
    first, last = config.get("counted_steps", [1, len(rates)])
    return Scenario(config["name"], rates, first, last)