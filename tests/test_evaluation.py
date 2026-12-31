import numpy as np

from swarm.arrivals import constant_rates
from swarm.config import SimConfig
from swarm.controllers import EqualSplit
from swarm.evaluation import Scenario, average_wait, run_seeds

CONFIG = SimConfig(num_zones=2, num_robots=4, mu=1, tau=((0, 2), (2, 0)))
CALM = Scenario("calm", constant_rates(30, [1, 1]), first_step=1, last_step=30)


def test_average_wait_counts_only_boxes_from_the_chosen_steps():
    # One zone. 1 box at step 1 is served at once. 2 boxes at step 2: one is
    # served at step 2 (wait 0), the other at step 3 (wait 1).
    arrivals = np.array([[1], [2], [0]])
    served = np.array([[1], [1], [1]])
    assert average_wait(arrivals, served, 1, 1) == 0
    assert average_wait(arrivals, served, 2, 2) == 0.5 # only the 2 boxes of step 2


def test_same_seeds_give_the_same_results():
    first, _ = run_seeds(lambda s: EqualSplit(), CALM, range(3), CONFIG)
    again, _ = run_seeds(lambda s: EqualSplit(), CALM, range(3), CONFIG)
    assert first.tolist() == again.tolist()


def test_every_seed_gets_a_new_controller():
    made = []

    def make(scenario):
        made.append(EqualSplit())
        return made[-1]

    run_seeds(make, CALM, range(3), CONFIG)
    assert len(made) == 3