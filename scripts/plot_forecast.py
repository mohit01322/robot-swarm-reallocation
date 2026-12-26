"""Plot Holt against a moving average while demand drifts upwards."""

import matplotlib.pyplot as plt
import numpy as np

from swarm.arrivals import drift_rates, sample_arrivals
from swarm.forecasting import Holt

NUM_STEPS = 100
SEED = 42
AHEAD = 5  # predict this many steps ahead
WINDOW = 10  # the moving average looks at this many steps

rates = drift_rates(NUM_STEPS, start=[2], end=[20])
boxes = sample_arrivals(rates, SEED)
holt = Holt(start_level=[2], alpha=0.2, beta=0.1)

target_steps, holt_line, average_line = [], [], []
for step in range(1, NUM_STEPS - AHEAD + 1):
    holt.update(boxes[step - 1])  # row 0 is step 1
    if step >= WINDOW:
        target_steps.append(step + AHEAD)
        holt_line.append(holt.forecast(AHEAD)[0])
        average_line.append(boxes[step - WINDOW : step, 0].mean())

steps = range(1, NUM_STEPS + 1)
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.scatter(steps, boxes[:, 0], color="lightgray", s=14, label="actual boxes")
ax.plot(steps, rates[:, 0], color="black", linestyle="--", label="true average")
ax.plot(target_steps, average_line, color="tab:orange", label="moving average")
ax.plot(target_steps, holt_line, color="tab:blue", label="Holt")
ax.set_title(f"Predicting {AHEAD} steps ahead while demand climbs")
ax.set_xlabel("step")
ax.set_ylabel("boxes per step")
ax.legend()
fig.tight_layout()
fig.savefig("docs/holt_forecast.png", dpi=150)

truth = rates[np.array(target_steps) - 1, 0]
print("Moving average, average miss:", round(np.abs(average_line - truth).mean(), 2))
print("Holt, average miss:", round(np.abs(holt_line - truth).mean(), 2))