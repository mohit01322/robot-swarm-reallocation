"""Turns a decimal plan into whole robots."""

import numpy as np


def round_moves(moves: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Round the total, then give the leftover robots to the biggest decimals."""
    moves = np.round(moves, 6)  # the solver may say 1.9999999 instead of 2
    whole = np.floor(moves).astype(int)
    decimals = moves - whole
    total = int(moves.sum() + 0.5)  # nearest whole number
    leftover = total - whole.sum()

    pairs = [(i, j) for i, j in np.ndindex(moves.shape) if decimals[i, j] > 0]
    pairs.sort(key=lambda pair: -decimals[pair])  # biggest decimal first
    for i, j in pairs:
        if leftover == 0:
            break
        if whole[i].sum() < present[i]:  # zone i still has a robot to send
            whole[i, j] += 1
            leftover -= 1
    return whole