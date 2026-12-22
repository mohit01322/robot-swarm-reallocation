# Design: zone simulator

What the simulator must do, agreed before any code is written.

## Terms

- **Zone**: one area of the warehouse. Zones are numbered 0 to Z-1.
- **Step**: one tick of the clock. Steps are numbered 1, 2, 3, ...
- **Box**: one unit of work that arrives in a zone and waits to be served.
- **μ (mu)**: boxes one robot clears per step, while it is in a zone.
- **τ (tau)**: `tau[i][j]` = steps a robot needs to walk from zone i to zone j (at least 1).
- **N**: total number of robots. Never changes.

## State (everything the simulator remembers between steps)

- `t`: the last step that finished.
- `queue[z]`: boxes waiting in zone z.
- `present[z]`: robots standing in zone z, able to serve.
- `in_transit`: robots walking. Each one is stored as (destination zone, step it arrives).

## Action (what a controller decides each step)

- `moves[i][j]`: how many robots leave zone i for zone j this step.
- Rules: `moves[i][i] = 0`, every entry is 0 or more, and zone i can't send more robots than `present[i]`.

## Order of events inside step t

1. **Leave**: robots in `moves` leave their zone and join `in_transit`, arriving at step `t + tau[i][j]`.
2. **Arrive**: robots in `in_transit` whose arrival step is `t` join `present` at their destination.
3. **Boxes arrive**: `queue[z] += arrivals[z]`.
4. **Serve**: each zone clears `served[z] = min(queue[z], mu * present[z])` boxes.
5. **Record**: add the queue left over in every zone to the total cost.

A robot that leaves at step 1 with τ = 2 walks during steps 1 and 2 and serves from step 3.
Changing this order changes the answers (see the example below).

## Cost

Total waiting = the sum, over every step and every zone, of the queue at the end of that step.
Unit: box-steps. One box waiting for one step costs 1.

## Invariants (must be true after every step; tests check each one)

1. **Robots conserved**: sum of `present` + number in `in_transit` = N.
2. **Boxes conserved**: new queue = old queue + arrivals - served, in every zone.
3. **No negatives**: every queue and every `present` count is 0 or more.
4. **Service limit**: `served[z] <= mu * present[z]`, so walking robots serve nobody.
5. **Can't over-send**: a zone never sends more robots than it has.

## Worked example (golden test): 21 → 4

Zone A (zone 0): 2 robots, 3 boxes/step. Zone B (zone 1): 3 robots, 1 box/step. μ = 1, τ = 2, 6 steps.

| Step | Do nothing: A robots | A queue | Move 2 from B at step 1: A robots | A queue |
|---|---|---|---|---|
| 1 | 2 | 1 | 2 | 1 |
| 2 | 2 | 2 | 2 | 2 |
| 3 | 2 | 3 | 4 | 1 |
| 4 | 2 | 4 | 4 | 0 |
| 5 | 2 | 5 | 4 | 0 |
| 6 | 2 | 6 | 4 | 0 |
| **Total** | | **21** | | **4** |

B's queue is 0 in both plans (it keeps enough robots for 1 box/step).
If boxes arrived *after* serving instead, "do nothing" would cost 39, not 21: A's queue would be 3, 4, ..., 8 = 33, and B's would be 1 after every step = 6.

## Not in this version

Robot batteries, breakdowns, box priorities, and grid paths (grid paths come on Day 17).