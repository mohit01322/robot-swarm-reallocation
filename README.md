# Robot Swarm Reallocation

[![tests](https://github.com/mohit01322/robot-swarm-reallocation/actions/workflows/tests.yml/badge.svg)](https://github.com/mohit01322/robot-swarm-reallocation/actions/workflows/tests.yml)

Look-ahead reallocation of a robot swarm under shifting demand.

Status: work in progress. Done so far: simulator design, config and state, seeded box arrivals (constant, shock and drift), the simulator step, an episode runner with two independent ways of counting waiting time, three baseline controllers (equal split, square-root staffing and a queue-aware version), a Holt demand forecaster with a CUSUM detector that restarts it after a sudden jump, a look-ahead (MPC) controller that uses the forecast to plan robot moves with a linear program and re-plans at every step, a fair comparison on 1,000 test seeds, a command line with config files, and automatic tests on every pull request.

## Plan

Built in 21 days, one module at a time, each with tests and a pull request.

## Design

How the simulator works (state, order of events in a step, invariants, and a worked example): [docs/design.md](docs/design.md)

## Results

Average wait per box, in steps, on 1,000 test seeds. Every setting of every controller was chosen on 100 other seeds and then frozen.

| Situation | MPC | Queue-aware, same forecast | Equal split | MPC against queue-aware (95% range) |
|---|---|---|---|---|
| Constant demand | 0.014 | 0.025 | 0.014 | better by 0.011 |
| Shock (one zone jumps from 0.8 to 4) | 0.473 | 0.326 | 4.319 | worse by 0.138 to 0.155 |
| Drift (the busy zone slowly changes) | 0.180 | 0.150 | 3.214 | worse by 0.028 to 0.033 |
| Shock during a drift | 1.300 | 1.469 | 4.891 | better by 0.143 to 0.194 |

![MPC's saving against each controller, with 95% ranges](docs/evaluation.png)

Each panel of the chart has its own scale.

MPC does not win everywhere. It is better in constant demand and in the hardest situation, a shock during a drift. In a plain shock and a plain drift, the simple rule is better, although MPC makes half as many trips or fewer (12 against 27, and 12 against 24). A likely reason is that MPC plans for average demand and keeps no safety margin, which matters when many robots are free. All numbers come from `scripts/evaluate.py` and are in `results/`.

## Long run

One run of 50,000 steps without a break (seed 3000), 250 times longer than a normal run. A shock during a drift comes back again and again. The run is cut into five equal parts, and the table shows how many boxes were waiting on average in each part.

| Controller | Part 1 | Part 2 | Part 3 | Part 4 | Part 5 | Most at once |
|---|---|---|---|---|---|---|
| Equal split | 48.0 | 54.7 | 51.3 | 50.1 | 50.5 | 175 |
| Queue-aware, same forecast | 2.50 | 2.41 | 2.49 | 2.47 | 2.54 | 63 |
| MPC | 2.61 | 2.62 | 2.78 | 2.63 | 2.71 | 48 |

No controller gets worse over time. This is one run on one seed, so it checks stability and not who is better. The numbers are in `results/long_run.csv`.

## Speed

Timing each part of MPC (`scripts/profile_mpc.py`) showed that 24% of the time went into building the same rows of the linear program again at every step. They are built once now. A step went from 1.20 to 0.90 ms on a MacBook Air (1,000 steps, plans of 6 steps), with exactly the same waiting and trips. With the tuned plans of 10 steps, the 50,000-step run took 62 seconds, about 1.2 ms per step.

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

## Run a situation yourself

A situation is a small config file, so no code has to change:

```bash
swarm run --config configs/shock.toml
```

This runs each controller once on one seed. It is for looking, not for deciding who is better.
