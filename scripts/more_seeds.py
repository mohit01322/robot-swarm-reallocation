"""MPC against two rivals in shock + drift, on 1,000 new seeds.

The number of seeds was fixed before the first run.
"""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from swarm import experiment as ex
from swarm.comparison import compare
from swarm.evaluation import run_seeds

SETTINGS = json.loads(Path("results/settings.json").read_text())
SCENARIO = ex.SCENARIOS[3]  # shock + drift
PLAYERS = ["MPC", "queue-aware + Holt + CUSUM", "MPC without CUSUM"]
SEEDS = range(2000, 3000)  # never used before


def waits(job):
    """Average waits of one player on one group of seeds."""
    name, seeds = job
    return run_seeds(
        lambda scenario: ex.make_controller(name, scenario, SETTINGS),
        SCENARIO, seeds, ex.CONFIG,
    )[0]


def main():
    groups = [SEEDS[i : i + 50] for i in range(0, len(SEEDS), 50)]
    with ProcessPoolExecutor() as pool:
        results = {
            name: np.concatenate(list(pool.map(waits, [(name, g) for g in groups])))
            for name in PLAYERS
        }
    rows = []
    for name in PLAYERS:
        c = compare(results[name], results["MPC"])  # above 0 = MPC saves waiting
        rows.append(dict(
            controller=name, seeds=len(SEEDS), wait=round(results[name].mean(), 3),
            mpc_saves=round(c.saving, 3), low=round(c.low, 3), high=round(c.high, 3),
            mpc_wins=c.wins, mpc_losses=c.losses, ties=c.ties,
        ))
    with open("results/more_seeds.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("  ".join(rows[0]))
    for row in rows:
        print("  ".join(str(value) for value in row.values()))


if __name__ == "__main__":
    main()