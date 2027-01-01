"""Choose every setting on the 100 tuning seeds and freeze them in a file."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from swarm import experiment as ex
from swarm.arrivals import sample_arrivals
from swarm.evaluation import run_seeds

ALPHAS, BETAS = [0.02, 0.05, 0.1, 0.2], [0.01, 0.02, 0.05]
SLACKS, THRESHOLDS = [0.5, 1, 1.5], [4, 8, 12, 16]
# CLEAR_STEPS of 100, 200 and 1,000 were tried too: the score changed by under 2%.
CLEAR_STEPS, HORIZONS = [3, 5, 8, 12, 20, 30, 50], [4, 6, 8, 10, 12, 15]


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


def total_wait(name: str, settings: dict) -> float:
    """Average wait on the tuning seeds, averaged over the three situations."""
    waits = [
        run_seeds(
            lambda sc: ex.make_controller(name, sc, settings),
            scenario, ex.TUNING_SEEDS, ex.CONFIG,
        )[0].mean()
        for scenario in ex.TUNING_SCENARIOS
    ]
    return float(np.mean(waits))


def best(pool, title: str, score, options: list):
    """Score every option at the same time and return the lowest."""
    scores = list(pool.map(score, options))
    winner = options[int(np.argmin(scores))]
    print(f"{title}: tried {len(options)}, best score {min(scores):.4f}")
    return winner


def main():
    grids = {
        "recent average": [dict(alpha=a) for a in ALPHAS],
        "Holt": [dict(alpha=a, beta=b) for a, b in product(ALPHAS, BETAS)],
        "Holt + CUSUM": [
            dict(alpha=a, beta=b, slack=k, threshold=t)
            for a, b, k, t in product(ALPHAS, BETAS, SLACKS, THRESHOLDS)
        ],
    }
    # The walking price is picked by hand before any result, never tuned.
    settings = {"walk_price": 0.1}
    with ProcessPoolExecutor() as pool:
        for name, options in grids.items():
            settings[name] = best(pool, name, partial(forecast_error, name), options)
        for player, key, values in [
            ("queue-aware + recent average", "clear_steps_average", CLEAR_STEPS),
            ("queue-aware + Holt + CUSUM", "clear_steps_forecast", CLEAR_STEPS),
            ("MPC", "horizon", HORIZONS),
        ]:
            options = [{**settings, key: value} for value in values]
            settings = best(pool, player, partial(total_wait, player), options)
    Path("results").mkdir(exist_ok=True)
    Path("results/settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(json.dumps(settings, indent=2))


if __name__ == "__main__":
    main()