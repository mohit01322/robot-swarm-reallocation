# Robot Swarm Reallocation

[![tests](https://github.com/mohit01322/robot-swarm-reallocation/actions/workflows/tests.yml/badge.svg)](https://github.com/mohit01322/robot-swarm-reallocation/actions/workflows/tests.yml)

Look-ahead reallocation of a robot swarm under shifting demand.

Status: work in progress. Done so far: simulator design, config and state, seeded box arrivals (constant, shock and drift), the simulator step, an episode runner with two independent ways of counting waiting time, three baseline controllers (equal split, square-root staffing and a queue-aware version), a Holt demand forecaster with a CUSUM detector that restarts it after a sudden jump, a look-ahead (MPC) controller that uses the forecast to plan robot moves with a linear program and re-plans at every step, and automatic tests on every pull request. First comparison done, see below.

## Plan

Built in 21 days, one module at a time, each with tests and a pull request.

## Design

How the simulator works (state, order of events in a step, invariants, and a worked example): [docs/design.md](docs/design.md)

## First results

Average wait per box, in steps, on 30 test seeds. Settings were chosen on 20 other seeds and then frozen.

| Situation | MPC | Queue-aware, same forecast | Equal split | MPC against queue-aware (95% range) |
|---|---|---|---|---|
| Constant demand | 0.014 | 0.036 | 0.014 | better by 0.019 to 0.027 |
| Shock (one zone jumps from 0.8 to 4) | 0.452 | 0.329 | 4.482 | worse by 0.071 to 0.175 |
| Drift (the busy zone slowly changes) | 0.241 | 0.196 | 3.378 | worse by 0.019 to 0.071 |

![MPC's saving against each controller, with 95% ranges](docs/evaluation.png)

MPC does not win everywhere. It sends fewer robots in a shock (16 trips against 43), but boxes wait longer. A likely reason is that it plans for average demand and keeps no safety margin. All numbers come from `scripts/evaluate.py` and are in `results/`.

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
