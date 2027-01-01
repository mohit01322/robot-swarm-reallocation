"""The Day 14 experiment: the warehouse, the situations and the players."""

from swarm.arrivals import add_shock, constant_rates, drift_rates, shock_rates
from swarm.config import SimConfig
from swarm.controllers import (
    EqualSplit,
    QueueAwareStaffing,
    SquareRootStaffing,
    WithForecast,
)
from swarm.evaluation import Scenario
from swarm.forecasting import Holt, HoltWithCusum, TrueRates
from swarm.mpc_controller import MPC

WALK = 3  # steps between any two zones
CONFIG = SimConfig(
    num_zones=4,
    num_robots=12,
    mu=1,
    tau=tuple(tuple(0 if i == j else WALK for j in range(4)) for i in range(4)),
)
DRIFT = drift_rates(200, [0.8, 0.8, 0.8, 4], [4, 0.8, 0.8, 0.8])
TUNING_SCENARIOS = [
    Scenario("constant", constant_rates(200, [0.8] * 4), 1, 200),
    Scenario("shock", shock_rates(200, [0.8] * 4, 0, 4, 81, 120), 81, 120),
    Scenario("drift", DRIFT, 1, 200),
]
# A surprise: the settings were frozen before this situation existed.
SCENARIOS = TUNING_SCENARIOS + [
    Scenario("shock + drift", add_shock(DRIFT, 1, 4, 81, 120), 81, 120),
]
PLAYERS = [
    "equal split",
    "square-root + recent average",
    "queue-aware + recent average",
    "queue-aware + Holt + CUSUM",
    "MPC",
    "MPC without CUSUM",
    "MPC with true rates",
]
TUNING_SEEDS = range(0, 100)
TEST_SEEDS = range(4000, 5000)  # new seeds, used only for the final test


def queue_aware(start, forecaster, clear_steps: int) -> WithForecast:
    staffing = QueueAwareStaffing(CONFIG, start, clear_steps)
    return WithForecast(staffing, forecaster, steps_ahead=WALK)


def make_forecaster(name: str, start, s: dict):
    """Build a NEW forecaster. start = average boxes per zone at step 1."""
    if name == "recent average":  # Holt without a trend: newer boxes count more
        return Holt(start, s["alpha"], beta=0)
    holt = Holt(start, s["alpha"], s["beta"])
    if name == "Holt":
        return holt
    return HoltWithCusum(holt, s["slack"], s["threshold"])


def make_controller(name: str, scenario: Scenario, s: dict):
    """Build a NEW controller. s = all the settings."""
    start = scenario.rates[0]

    def forecaster(which):
        return make_forecaster(which, start, s[which])

    if name == "equal split":
        return EqualSplit()
    if name == "square-root + recent average":
        staffing = SquareRootStaffing(CONFIG, start)
        return WithForecast(staffing, forecaster("recent average"), steps_ahead=WALK)
    if name == "queue-aware + recent average":
        return queue_aware(start, forecaster("recent average"), s["clear_steps_average"])
    if name == "queue-aware + Holt + CUSUM":
        return queue_aware(start, forecaster("Holt + CUSUM"), s["clear_steps_forecast"])
    if name == "MPC":
        chosen = forecaster("Holt + CUSUM")
    elif name == "MPC without CUSUM":
        chosen = forecaster("Holt")
    elif name == "MPC with true rates":
        chosen = TrueRates(scenario.rates)
    else:
        raise ValueError(f"unknown controller: {name}")
    return MPC(CONFIG, chosen, s["horizon"], s["walk_price"])