"""Fixed setup of one simulation run."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SimConfig:
    """Facts about the warehouse that never change during a run."""

    num_zones: int
    num_robots: int
    mu: int  # boxes one robot clears per step
    tau: tuple[tuple[int, ...], ...]  # tau[i][j] = steps to walk from zone i to j

    def __post_init__(self):
        if self.num_zones < 1:
            raise ValueError("num_zones must be at least 1")
        if self.num_robots < 1:
            raise ValueError("num_robots must be at least 1")
        if self.mu < 1:
            raise ValueError("mu must be at least 1")
        self._check_tau()

    def _check_tau(self):
        if len(self.tau) != self.num_zones:
            raise ValueError("tau must have one row per zone")
        for i, row in enumerate(self.tau):
            if len(row) != self.num_zones:
                raise ValueError("each tau row must have one entry per zone")
            for j, steps in enumerate(row):
                if i == j and steps != 0:
                    raise ValueError("tau from a zone to itself must be 0")
                if i != j and steps < 1:
                    raise ValueError("tau between two zones must be at least 1")