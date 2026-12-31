"""Paired comparison: did MPC make boxes wait less, and how sure are we?"""

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Comparison:
    """How much waiting MPC saves against one other controller."""

    saving: float  # average of (other - mpc); plus = MPC is better
    low: float  # the 95% range goes from low ...
    high: float  # ... to high
    wins: int
    losses: int
    ties: int


def compare(other: np.ndarray, mpc: np.ndarray) -> Comparison:
    """Paired comparison: entry i of both arrays must come from the same seed."""
    if len(other) != len(mpc) or len(other) < 2:
        raise ValueError("need the same seeds for both, and at least 2 of them")
    saved = other - mpc
    n = len(saved)
    standard_error = saved.std(ddof=1) / np.sqrt(n)
    margin = stats.t.ppf(0.975, n - 1) * standard_error
    tie = np.isclose(saved, 0)
    return Comparison(
        saving=float(saved.mean()),
        low=float(saved.mean() - margin),
        high=float(saved.mean() + margin),
        wins=int((~tie & (saved > 0)).sum()),
        losses=int((~tie & (saved < 0)).sum()),
        ties=int(tie.sum()),
    )