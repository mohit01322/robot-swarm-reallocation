import csv

import pytest

from swarm import experiment as ex
from swarm.cli import main
from swarm.evaluation import run_seeds
from swarm.scenario_file import load_config


def test_run_prints_and_saves_every_controller(tmp_path, capsys):
    file = tmp_path / "shock.csv"
    main(["run", "--config", "configs/shock.toml", "--save", str(file)])
    rows = list(csv.DictReader(file.open()))
    printed = capsys.readouterr().out
    wanted = load_config("configs/shock.toml")["controllers"]
    assert [row["controller"] for row in rows] == wanted
    assert all(name in printed for name in wanted)

    # Equal split must wait exactly as long as in the evaluation.
    waits, _ = run_seeds(
        lambda scenario: ex.make_controller("equal split", scenario, {}),
        ex.SCENARIOS[1], [4000], ex.CONFIG,
    )
    assert float(rows[0]["wait"]) == round(waits[0], 3)


def test_forgetting_the_config_is_an_error():
    with pytest.raises(SystemExit):
        main(["run"])