"""Run every controller once on the 1,000 test seeds, with the frozen settings."""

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
    """One player in one situation at one walking price, on all test seeds."""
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
    jobs += [("MPC", 1, price) for price in PRICES if price != frozen]  # 1 = shock
    outcomes = {}
    with ProcessPoolExecutor() as pool:
        for job, outcome in zip(jobs, pool.map(run, jobs)):
            outcomes[job] = outcome
            print(f"{len(outcomes)} of {len(jobs)} done", flush=True)

    summary = []
    for i, name in product(range(len(ex.SCENARIOS)), ex.PLAYERS):
        waits, trips = outcomes[name, i, frozen]
        c = compare(waits, outcomes["MPC", i, frozen][0])  # this one minus MPC
        summary.append(dict(
            scenario=ex.SCENARIOS[i].name, controller=name,
            wait=round(waits.mean(), 3), trips=round(trips.mean(), 1),
            mpc_saves=round(c.saving, 3), low=round(c.low, 3), high=round(c.high, 3),
            mpc_wins=c.wins, mpc_losses=c.losses, ties=c.ties,
        ))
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