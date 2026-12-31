# MPC: planning robot moves a few steps ahead

What the MPC controller must do, agreed before any code is written.
MPC stands for model predictive control. Terms like zone, μ and τ are defined in [design.md](design.md).

## The idea

At every step, the controller:

1. **Predicts** the boxes for the next `H` steps (Holt + CUSUM).
2. **Plans** the robot moves for all `H` steps by solving one linear program (LP).
3. **Does only the first step** of the plan.
4. **Plans again** at the next step, using the real queues.

Predictions are never exactly right. Planning again at every step corrects mistakes early.

## What it knows before planning

Step `k = 1` is the step about to run, and `k = H` is the last step of the plan.

- `H`: the horizon, how many steps it looks ahead.
- `a[k][i]`: predicted boxes for zone i at step k. This is `forecast(k)`.
- `q[0][i]`: boxes waiting in zone i now.
- `n[0][i]`: robots standing in zone i now.
- `p[k][i]`: robots already walking that reach zone i at step k.
- `c`: the walking price, for one robot walking for one step.

## Choices (what the LP picks, for every step k)

- `u[k][i][j]`: robots that leave zone i for zone j.
- `s[k][i]`: boxes served in zone i.
- `q[k][i]`: boxes left over in zone i at the end of the step.
- `n[k][i]`: robots standing in zone i while boxes are served.

Every choice must be 0 or more. Decimals are allowed.

## Goal (make this as small as possible)

```
sum over all steps k and zones i of  q[k][i]
  +  c * sum over all steps k and pairs i, j of  tau[i][j] * u[k][i][j]
```

The first part is the total predicted waiting, in box-steps. The second part is the price of walking.

## Rules (for every step k and zone i)

1. **Boxes:** `q[k][i] = q[k-1][i] + a[k][i] - s[k][i]`
2. **Can't serve boxes that aren't there:** `s[k][i] <= q[k-1][i] + a[k][i]`
3. **Can't serve more than the robots can clear:** `s[k][i] <= mu * n[k][i]`
4. **Can't send more robots than the zone has:** `sum over j of u[k][i][j] <= n[k-1][i]`
5. **Robots:** `n[k][i] = n[k-1][i] - (robots sent at step k) + (robots arriving at step k)`

In rule 5, the robots arriving in zone i at step k are `p[k][i]`, plus every planned `u[k - tau[j][i]][j][i]` that left zone j exactly `tau[j][i]` steps earlier.

These are the simulator's own rules. A robot that arrives at step k serves in step k, but can leave again only at step k + 1.

## Worked example: 21 → 4 with a short plan

Zone A: 2 robots, 3 boxes per step. Zone B: 3 robots, 1 box per step. μ = 1, τ = 2, c = 0.1, no queues at the start.
The table shows A's queue. B's queue is 0 in both plans.

| Plan | Step 1 | Step 2 | Step 3 | Goal, H = 1 | Goal, H = 3 |
|---|---|---|---|---|---|
| Send nobody | 1 | 2 | 3 | **1** | 6 |
| Send 2 from B at step 1 | 1 | 2 | 1 | 1.4 | **4.4** |

The walking price is 2 robots * 2 steps * 0.1 = 0.4.
With H = 1 the best plan is to send nobody, because it sees the price but not the gain. With H = 3 it sends the 2 robots.

**So H must be at least τ + 1**, or moving a robot never looks worth it.

**The price c matters too.** With c = 1 and H = 3, sending 2 robots costs 4 + 4 = 8, which is more than 6, so nobody moves. If c is too high, robots stay even when help is needed. If it is too low, they walk for tiny gains.

## Why an LP and not whole robots only

Allowing only whole robots makes this an integer program, which is usually slower to solve, and we solve a new one at every step. So we let the LP use decimals and turn its first step into whole robots afterwards.

**Danger:** always rounding down can freeze the system. Example: A needs help, and B and C can each spare only 0.9 of a robot. Rounding down sends 0 from both at every step, so A's queue keeps growing.

**Fix:** round the total to the nearest whole number (0.9 + 0.9 = 1.8, so 2 robots), then give the robots to the biggest decimals first, never more than a zone has. `tests/test_mpc_controller.py` has a test that fails with rounding down and passes with this fix.
## Known limits

- The plan is only as good as the predictions.
- It treats the prediction as certain. It doesn't know how sure the forecaster is.
- It can't see anything after step H.
- `H` and `c` must be chosen on the tuning seeds, then frozen.
