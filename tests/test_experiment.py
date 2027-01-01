import pytest

from swarm import experiment as ex
from swarm.evaluation import run_seeds

SETTINGS = {
    "recent average": {"alpha": 0.1},
    "Holt": {"alpha": 0.1, "beta": 0.05},
    "Holt + CUSUM": {"alpha": 0.1, "beta": 0.05, "slack": 1, "threshold": 10},
    "square-root + recent average": {"margin": 1},
    "queue-aware + recent average": {"margin": 1, "clear_steps": 5},
    "queue-aware + Holt + CUSUM": {"margin": 1, "clear_steps": 5},
    "MPC": {"horizon": 4, "walk_price": 0.1},
}

def test_no_seed_is_used_for_both_tuning_and_testing():
    assert set(ex.TUNING_SEEDS) & set(ex.TEST_SEEDS) == set()


@pytest.mark.parametrize("name", ex.PLAYERS)
def test_every_player_can_finish_a_shock_run(name):
    shock = ex.SCENARIOS[1]
    waits, _ = run_seeds(
        lambda scenario: ex.make_controller(name, scenario, SETTINGS),
        shock, [0], ex.CONFIG,
    )
    assert waits[0] >= 0