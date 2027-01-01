"""The command line: swarm run --config configs/long.toml"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from swarm import experiment as ex
from swarm.arrivals import sample_arrivals
from swarm.controllers import equal_start
from swarm.evaluation import Scenario, average_wait
from swarm.runner import run_episode
from swarm.scenario_file import build_scenario, load_config


def run_one(name: str, scenario: Scenario, boxes: np.ndarray, settings: dict) -> dict:
    """Run one controller and sum up what happened."""
    controller = ex.make_controller(name, scenario, settings)
    result = run_episode(controller, ex.CONFIG, equal_start(ex.CONFIG), boxes)
    wait = average_wait(
        boxes, result.served, scenario.first_step, scenario.last_step
    )
    waiting = result.queues.sum(axis=1)  # boxes waiting in all zones, per step
    row = {
        "controller": name,
        "steps": len(boxes),
        "wait": round(wait, 3),
        "trips": int(result.robots_sent.sum()),
        "most_waiting": int(waiting.max()),
    }
    for number, part in enumerate(np.array_split(waiting, 5), start=1):
        row[f"part_{number}"] = round(float(part.mean()), 2)
    return row


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(prog="swarm")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run the situation in a config file")
    run.add_argument("--config", required=True)
    run.add_argument("--save", help="also write the results to this CSV file")
    options = parser.parse_args(arguments)

    config = load_config(options.config)
    scenario = build_scenario(config)
    boxes = sample_arrivals(scenario.rates, config["seed"])
    settings = json.loads(Path(config["settings"]).read_text())
    rows = []
    for name in config["controllers"]:
        start = time.perf_counter()
        rows.append(run_one(name, scenario, boxes, settings))
        for key, value in rows[-1].items():
            print(f"{key:13}{value}")
        print(f"{'seconds':13}{time.perf_counter() - start:.1f}\n", flush=True)

    if options.save:
        with open(options.save, "w", newline="") as file:
            writer = csv.DictWriter(file, rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()