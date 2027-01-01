"""Run every controller once on the 1,000 test seeds, with the frozen settings."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from swarm import experiment as ex
from swarm.comparison import compare
from swarm.evaluation import run_seeds

SETTINGS = json.loads(Path("results/settings.json").read_text())
PART = 100  # seeds per job, so that every core stays busy until the end


def run(job):
    """One player in one situation, on one part of the test seeds."""
    number, name, first = job
    seeds = ex.TEST_SEEDS[first : first + PART]
    return run_seeds(
        lambda scenario: ex.make_controller(name, scenario, SETTINGS),
        ex.SCENARIOS[number], seeds, ex.CONFIG,
    )


def main():
    parts = range(0, len(ex.TEST_SEEDS), PART)
    jobs = list(product(range(len(ex.SCENARIOS)), ex.PLAYERS, parts))
    waits, trips = {}, {}
    with ProcessPoolExecutor() as pool:
        for done, (job, outcome) in enumerate(zip(jobs, pool.map(run, jobs)), start=1):
            player = job[:2]  # (situation, name)
            waits[player] = np.append(waits.get(player, []), outcome[0])
            trips[player] = np.append(trips.get(player, []), outcome[1])
            print(f"\r{done} of {len(jobs)} done", end="", flush=True)
    print()

    rows = []
    for number, name in waits:
        c = compare(waits[number, name], waits[number, "MPC"])  # this one minus MPC
        rows.append(dict(
            scenario=ex.SCENARIOS[number].name, controller=name,
            wait=round(waits[number, name].mean(), 3),
            trips=round(trips[number, name].mean(), 1),
            mpc_saves=round(c.saving, 3), low=round(c.low, 3), high=round(c.high, 3),
            mpc_wins=c.wins, mpc_losses=c.losses, ties=c.ties,
        ))
    with open("results/summary.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("  ".join(rows[0]))
    for row in rows:
        print("  ".join(str(value) for value in row.values()))


if __name__ == "__main__":
    main()