"""Draw MPC's saving against each controller, with its 95% range."""

import csv

import matplotlib.pyplot as plt

OTHERS = [
    "square-root + recent average",
    "queue-aware + recent average",
    "queue-aware + Holt + CUSUM",
]
SITUATIONS = ["constant", "shock", "drift", "shock + drift"]
with open("results/summary.csv") as file:
    rows = {(row["scenario"], row["controller"]): row for row in csv.DictReader(file)}

fig, axes = plt.subplots(1, 4, figsize=(14, 3), sharey=True)
for ax, scenario in zip(axes, SITUATIONS):
    for y, name in enumerate(OTHERS):
        row = rows[scenario, name]
        low, saving, high = (float(row[key]) for key in ("low", "mpc_saves", "high"))
        ax.plot([low, high], [y, y], color="#2a78d6", linewidth=2)
        ax.plot(saving, y, "o", color="#2a78d6", markersize=8)
    ax.axvline(0, color="#52514e", linewidth=1)
    ax.margins(x=0.15, y=0.25)
    ax.set_title(scenario)
    ax.set_xlabel("steps saved per box by MPC\n(left of 0 = MPC is worse)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
axes[0].set_yticks(range(len(OTHERS)), [f"vs {name}" for name in OTHERS])
axes[0].invert_yaxis()
fig.tight_layout()
fig.savefig("docs/evaluation.png", dpi=150)