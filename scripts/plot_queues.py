"""Plot the queue in every zone while equal split faces a shock in zone A."""

import matplotlib.pyplot as plt

from swarm.arrivals import sample_arrivals, shock_rates
from swarm.config import SimConfig
from swarm.controllers import EqualSplit, equal_start
from swarm.runner import run_episode

NUM_STEPS = 200
SEED = 42

config = SimConfig(
    num_zones=4,
    num_robots=12,
    mu=1,
    tau=((0, 3, 3, 3), (3, 0, 3, 3), (3, 3, 0, 3), (3, 3, 3, 0)),
)
rates = shock_rates(
    NUM_STEPS, base=[2, 2, 2, 2], zone=0, shock_rate=6, first_step=60, last_step=90
)
arrivals = sample_arrivals(rates, SEED)
result = run_episode(EqualSplit(), config, equal_start(config), arrivals)

steps = range(1, NUM_STEPS + 1)
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.axvspan(60, 90, color="tab:orange", alpha=0.2, label="shock in zone A")
for z, name in enumerate("ABCD"):
    ax.plot(steps, result.queues[:, z], label=f"zone {name}")
ax.set_title("Equal split: boxes waiting in each zone")
ax.set_xlabel("step")
ax.set_ylabel("boxes left at end of step")
ax.legend()
fig.tight_layout()
fig.savefig("docs/equal_split_queues.png", dpi=150)
print("Total waiting:", result.total_waiting, "box-steps")
print("Saved docs/equal_split_queues.png")