# Robot Swarm Reallocation

Look-ahead reallocation of a robot swarm under shifting demand.

Status: work in progress. Done so far: simulator design, package skeleton, the config and state data structures, seeded box arrivals (constant, shock and drift), and the simulator step, tested against a hand-worked example.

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