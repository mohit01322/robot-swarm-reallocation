"""Choose every setting on the 100 tuning seeds and freeze them in a file."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from swarm import experiment as ex
from swarm.arrivals import sample_arrivals
from swarm.evaluation import run_seeds


def options(**lists) -> list[dict]:
    """Every combination: options(a=[1, 2], b=[3, 4]) gives 4 dictionaries."""
    return [dict(zip(lists, values)) for values in product(*lists.values())]


ALPHA, BETA = [0.02, 0.05, 0.1, 0.2], [0.01, 0.02, 0.05]
MARGIN, CLEAR_STEPS = [0, 1, 1.5, 2, 3, 4, 5], [5, 12, 30, 50, 100, 200]
HORIZON, WALK_PRICE = [4, 6, 8, 10, 12, 15], [0, 0.1, 0.3, 0.5, 1, 2]
FORECASTERS = {
    "recent average": options(alpha=ALPHA),
    "Holt": options(alpha=ALPHA, beta=BETA),
    "Holt + CUSUM": options(
        alpha=ALPHA, beta=BETA, slack=[0.5, 1, 1.5], threshold=[4, 8, 12, 16]
    ),
}
PLAYERS = {
    "square-root + recent average": options(margin=MARGIN),
    "queue-aware + recent average": options(margin=MARGIN, clear_steps=CLEAR_STEPS),
    "queue-aware + Holt + CUSUM": options(margin=MARGIN, clear_steps=CLEAR_STEPS),
    "MPC": options(horizon=HORIZON, walk_price=WALK_PRICE),
}


def forecast_error(name: str, option: dict) -> float:
    """Average squared miss when predicting 1 to WALK + 1 steps ahead."""
    misses = []
    for scenario in ex.TUNING_SCENARIOS:
        # Put all seeds side by side, like one building with 400 zones. Faster.
        boxes = np.hstack([sample_arrivals(scenario.rates, s) for s in ex.TUNING_SEEDS])
        start = np.tile(scenario.rates[0], len(ex.TUNING_SEEDS))
        forecaster = ex.make_forecaster(name, start, option)
        for row in range(len(boxes) - ex.WALK - 1):
            forecaster.update(boxes[row])
            for h in range(1, ex.WALK + 2):
                misses.append((forecaster.forecast(h) - boxes[row + h]) ** 2)
    return float(np.mean(misses))


def total_wait(name: str, settings: dict, option: dict) -> float:
    """Average wait on the tuning seeds, averaged over the three situations."""
    settings = {**settings, name: option}
    waits = [
        run_seeds(
            lambda sc: ex.make_controller(name, sc, settings),
            scenario, ex.TUNING_SEEDS, ex.CONFIG,
        )[0].mean()
        for scenario in ex.TUNING_SCENARIOS
    ]
    return float(np.mean(waits))


def main():
    settings, table = {}, []
    with ProcessPoolExecutor() as pool:
        for name, choices in {**FORECASTERS, **PLAYERS}.items():
            if name in FORECASTERS:
                score = partial(forecast_error, name)
            else:
                score = partial(total_wait, name, settings)
            scores = []
            for number in pool.map(score, choices):  # all cores at the same time
                scores.append(number)
                print(f"\r{name}: {len(scores)} of {len(choices)}", end="", flush=True)
            settings[name] = choices[int(np.argmin(scores))]  # the lowest score wins
            print(f", best {settings[name]}, score {min(scores):.4f}")
            for option, number in zip(choices, scores):
                row = dict(name=name, option=json.dumps(option), score=round(number, 4))
                table.append(row)

    Path("results/settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    with open("results/tuning.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()