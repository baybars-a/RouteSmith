"""Action generators and the evaluation-only hindsight references."""

from __future__ import annotations

import numpy as np


def uniform(n: int, m: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(m, size=n)


def shuffle(assignments: np.ndarray, seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(assignments) for _ in range(n)])


def oracle(y: np.ndarray, cost: np.ndarray, cap: float = np.inf) -> np.ndarray | None:
    """Exact binary optimum. Each upgrade buys exactly one more success."""
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Binary rewards required")
    rows = np.arange(len(y))
    cheapest = cost.argmin(axis=1)
    paid = cost[rows, cheapest]
    remaining = cap * len(y) - paid.sum()
    if remaining < -1e-12:
        return None
    win_cost = np.where(y == 1, cost, np.inf)
    delta = win_cost.min(axis=1) - paid
    order = delta.argsort(kind="stable")
    upgrade = order[np.isfinite(delta[order]) & (np.cumsum(delta[order]) <= remaining + 1e-12)]
    cheapest[upgrade] = win_cost[upgrade].argmin(axis=1)
    return cheapest


def lookup(actions: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Supports one action per question or repeated assignments over the same panel."""
    if (
        actions.shape[-1] != len(values)
        or actions.dtype.kind not in "iu"
        or (actions < 0).any()
        or (actions >= values.shape[1]).any()
    ):
        raise ValueError("Invalid model assignments")
    return values[np.arange(len(values)), actions]
