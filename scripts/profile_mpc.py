"""Show where the time goes when MPC runs for 1,000 steps."""

import json
import time
from pathlib import Path

import numpy as np

from swarm import experiment as ex
from swarm import mpc_plan
from swarm.arrivals import sample_arrivals
from swarm.controllers import equal_start
from swarm.runner import run_episode

SETTINGS = json.loads(Path("results/settings.json").read_text())
SCENARIO = ex.SCENARIOS[3]  # shock + drift, 200 steps
BOXES = np.tile(sample_arrivals(SCENARIO.rates, seed=0), (5, 1))
PARTS = ["limit_rows", "diary_rows", "linprog"]  # functions used by plan_moves
seconds = dict.fromkeys(PARTS, 0.0)


def add_stopwatch(name: str) -> None:
    """Time every call of one function in mpc_plan.py."""
    original = getattr(mpc_plan, name)

    def timed(*args, **kwargs):
        start = time.perf_counter()
        answer = original(*args, **kwargs)
        seconds[name] += time.perf_counter() - start
        return answer

    setattr(mpc_plan, name, timed)


def main():
    for name in PARTS:
        add_stopwatch(name)
    mpc = ex.make_controller("MPC", SCENARIO, SETTINGS)
    start = time.perf_counter()
    result = run_episode(mpc, ex.CONFIG, equal_start(ex.CONFIG), BOXES)
    total = time.perf_counter() - start

    for name, used in seconds.items():
        print(f"{name:15} {used:6.3f} s  {used / total:4.0%}")
    rest = total - sum(seconds.values())
    print(f"{'everything else':15} {rest:6.3f} s  {rest / total:4.0%}")
    print(f"{'total':15} {total:6.3f} s  = {total / len(BOXES) * 1000:.2f} ms per step")
    print(f"total waiting {result.total_waiting}, trips {result.robots_sent.sum()}")


if __name__ == "__main__":
    main()