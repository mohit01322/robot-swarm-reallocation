# Robot Swarm Reallocation

[![tests](https://github.com/mohit01322/robot-swarm-reallocation/actions/workflows/tests.yml/badge.svg)](https://github.com/mohit01322/robot-swarm-reallocation/actions/workflows/tests.yml)

Look-ahead reallocation of a robot swarm under shifting demand.

Status: work in progress. Done so far: simulator design, config and state, seeded box arrivals (constant, shock and drift), the simulator step, an episode runner with two independent ways of counting waiting time, three baseline controllers (equal split, square-root staffing and a queue-aware version), a Holt demand forecaster with a CUSUM detector that restarts it after a sudden jump, a look-ahead (MPC) controller that uses the forecast to plan robot moves with a linear program and re-plans at every step, and automatic tests on every pull request. The controllers have not been compared yet.

## Plan

Built in 21 days, one module at a time, each with tests and a pull request.

## Design

How the simulator works (state, order of events in a step, invariants, and a worked example): [docs/design.md](docs/design.md)

## Install and run tests

Needs Python 3.11 or newer.

```bash
git clone https://github.com/mohit01322/robot-swarm-reallocation.git
cd robot-swarm-reallocation
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```