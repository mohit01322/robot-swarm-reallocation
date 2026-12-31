"""Run every controller once on the 30 test seeds, with the frozen settings."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from swarm import experiment as ex
from swarm.comparison import compare
from swarm.evaluation import run_seeds

RESULTS = Path("results")
SETTINGS = json.loads((RESULTS / "settings.json").read_text())
PRICES = [0, 0.03, 0.1, 0.3, 1]  # the walking price sweep, shock only


def run(job):
    """One player in one situation at one walking price, on all 30 seeds."""
    name, scenario_number, price = job
    settings = {**SETTINGS, "walk_price": price}
    return run_seeds(
        lambda scenario: ex.make_controller(name, scenario, settings),
        ex.SCENARIOS[scenario_number], ex.TEST_SEEDS, ex.CONFIG,
    )


def save(filename: str, rows: list[dict]) -> None:
    with open(RESULTS / filename, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    frozen = SETTINGS["walk_price"]
    jobs = [(n, i, frozen) for i, n in product(range(len(ex.SCENARIOS)), ex.PLAYERS)]
    sweep = [("MPC", 1, price) for price in PRICES]  # 1 = shock
    with ProcessPoolExecutor() as pool:
        outcomes = dict(zip(jobs + sweep, pool.map(run, jobs + sweep)))

    runs, summary = [], []
    for name, i, _ in jobs:
        waits, trips = outcomes[name, i, frozen]
        scenario = ex.SCENARIOS[i].name
        for seed, wait, trip in zip(ex.TEST_SEEDS, waits, trips):
            runs.append(dict(scenario=scenario, controller=name, seed=seed,
                             wait=round(wait, 6), trips=trip))
        c = compare(waits, outcomes["MPC", i, frozen][0])  # this one minus MPC
        summary.append(dict(
            scenario=scenario, controller=name,
            wait=round(waits.mean(), 3), trips=round(trips.mean(), 1),
            mpc_saves=round(c.saving, 3), low=round(c.low, 3), high=round(c.high, 3),
            mpc_wins=c.wins, mpc_losses=c.losses, ties=c.ties,
        ))
    save("runs.csv", runs)
    save("summary.csv", summary)
    save("price_sweep.csv", [
        dict(walk_price=price, wait=round(outcomes["MPC", 1, price][0].mean(), 3),
             trips=round(outcomes["MPC", 1, price][1].mean(), 1))
        for price in PRICES
    ])
    print("  ".join(summary[0]))
    for row in summary:
        print("  ".join(str(value) for value in row.values()))


if __name__ == "__main__":
    main()