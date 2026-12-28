"""Plot Holt with and without CUSUM when demand suddenly jumps."""

import matplotlib.pyplot as plt

from swarm.arrivals import sample_arrivals, shock_rates
from swarm.forecasting import Holt, HoltWithCusum

NUM_STEPS = 100
JUMP, JUMP_ENDS = 41, 70  # the shock is on from step 41 to step 70
SLACK, THRESHOLD = 1, 10  # hand-picked, tuned later
NUM_SEEDS = 10

rates = shock_rates(NUM_STEPS, [2], 0, 8, JUMP, JUMP_ENDS)


def watch(seed):
    """One run: the boxes, both forecasts, and the steps with an alarm."""
    boxes = sample_arrivals(rates, seed)
    plain = Holt([2], alpha=0.2, beta=0.1)
    guarded = HoltWithCusum(Holt([2], alpha=0.2, beta=0.1), SLACK, THRESHOLD)
    plain_line, guarded_line, alarm_steps = [], [], []
    for step in range(1, NUM_STEPS + 1):
        plain.update(boxes[step - 1])  # row 0 is step 1
        if guarded.update(boxes[step - 1])[0]:
            alarm_steps.append(step)
        plain_line.append(plain.forecast(1)[0])
        guarded_line.append(guarded.forecast(1)[0])
    return boxes, plain_line, guarded_line, alarm_steps


for seed in range(NUM_SEEDS):
    alarm_steps = watch(seed)[3]
    calm = sum(step < JUMP for step in alarm_steps)
    rush = [step for step in alarm_steps if JUMP <= step <= JUMP_ENDS]
    delay = rush[0] - JUMP if rush else "missed"
    # The first alarm in the rush is the real one, the others are false.
    false = f"calm {calm}, rush {len(rush[1:])}"
    print(f"seed {seed}: delay {delay}, false alarms: {false}")

boxes, plain_line, guarded_line, alarm_steps = watch(seed=0)
steps = range(1, NUM_STEPS + 1)
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.scatter(steps, boxes[:, 0], color="lightgray", s=14, label="actual boxes")
ax.plot(steps, rates[:, 0], color="black", linestyle="--", label="true average")
ax.plot(steps, plain_line, color="tab:orange", label="Holt alone")
ax.plot(steps, guarded_line, color="tab:blue", label="Holt with CUSUM")
for number, step in enumerate(alarm_steps):
    ax.axvline(step, color="tab:red", alpha=0.4, label="alarm" if number == 0 else None)
ax.set_title("A sudden jump: Holt alone against Holt with CUSUM")
ax.set_xlabel("step")
ax.set_ylabel("boxes per step")
ax.legend()
fig.tight_layout()
fig.savefig("docs/cusum_restart.png", dpi=150)