"""Plot zone A's average rate and actual boxes for each scenario."""

import matplotlib.pyplot as plt

from swarm.arrivals import constant_rates, drift_rates, sample_arrivals, shock_rates

NUM_STEPS = 100
SEED = 42

scenarios = {
    "Constant": constant_rates(NUM_STEPS, base=[2, 2]),
    "Shock": shock_rates(
        NUM_STEPS, base=[2, 2], zone=0, shock_rate=8, first_step=40, last_step=60
    ),
    "Drift": drift_rates(NUM_STEPS, start=[2, 8], end=[8, 2]),
}

steps = range(1, NUM_STEPS + 1)
fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, sharey=True)

for ax, (name, rates) in zip(axes, scenarios.items()):
    boxes = sample_arrivals(rates, SEED)
    ax.step(steps, rates[:, 0], where="mid", color="tab:blue", label="average rate")
    ax.scatter(steps, boxes[:, 0], color="tab:orange", s=14, label="actual boxes")
    ax.set_title(f"{name} (zone A)")
    ax.set_ylabel("boxes per step")

axes[0].legend(loc="upper right")
axes[-1].set_xlabel("step")
fig.tight_layout()
fig.savefig("docs/arrivals.png", dpi=150)
print("Saved docs/arrivals.png")