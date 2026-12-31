"""Validation-only calibration and outcome-free application of rules."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np


@dataclass(frozen=True)
class Rule:
    kind: str
    parameter: float = 0
    left: int = 0
    right: int = 0
    penalties: tuple[float, ...] = ()

    def decide(self, scores: np.ndarray) -> np.ndarray:
        if self.kind == "fixed":
            return np.full(len(scores), self.left, dtype=int)
        if self.kind == "threshold":
            return np.where(scores[:, 0] <= self.parameter, self.left, self.right)
        if self.kind == "multi":
            return (scores - self.parameter * np.asarray(self.penalties)).argmax(axis=1)
        raise ValueError(self.kind)


def options(kind: str, x: np.ndarray, y: np.ndarray, cost: np.ndarray, train_cost: np.ndarray):
    """Yield validation (quality count, total spend, rule). Tied scores stay together."""
    m = y.shape[1]
    if kind == "multi":
        penalty = tuple(train_cost / train_cost.max())
        for scale in np.r_[0.0, np.geomspace(0.001, 100, 160)]:
            rule = Rule(kind, scale, penalties=penalty)
            i = np.arange(len(x)), rule.decide(x)
            yield y[i].sum(), cost[i].sum(), rule
        anchors = range(m)
    else:
        order = x[:, 0].argsort(kind="stable")
        values = x[order, 0]
        cuts = np.flatnonzero(np.diff(values) > 0)
        pairs = permutations(range(m), 2) if kind == "length" else [(m - 1, 0)]
        for a, b in pairs:
            quality = y[:, b].sum() + np.cumsum(y[order, a] - y[order, b])[cuts]
            expense = cost[:, b].sum() + np.cumsum(cost[order, a] - cost[order, b])[cuts]
            for q, c, j in zip(quality, expense, cuts):
                yield q, c, Rule("threshold", float(values[j]), a, b)
        anchors = range(m) if kind == "length" else [0, m - 1]
    for a in anchors:
        yield y[:, a].sum(), cost[:, a].sum(), Rule("fixed", left=a)


def calibrate(
    kind: str,
    x: np.ndarray,
    y: np.ndarray,
    cost: np.ndarray,
    train_cost: np.ndarray,
    caps: dict[str, float],
) -> dict[str, Rule]:
    candidates = list(options(kind, x, y, cost, train_cost))
    selected = {}
    for label, cap in caps.items():
        allowed = [row for row in candidates if row[1] <= cap * len(y) + 1e-12]
        if not allowed:
            raise ValueError(f"No validation option meets {label}")
        selected[label] = max(allowed, key=lambda r: (r[0], -r[1]))[2]
    return selected


def pareto(cost: np.ndarray, quality: np.ndarray) -> np.ndarray:
    return np.array(
        [
            not np.any((cost <= c) & (quality >= q) & ((cost < c) | (quality > q)))
            for c, q in zip(cost, quality)
        ]
    )


def mixture(points: np.ndarray, target: float, *, match_quality: bool = False) -> float:
    """Best convex pair at the exact requested coordinate. No extrapolation."""
    candidates = []
    for a in points:
        if np.isclose(a[0], target, rtol=0, atol=1e-12):
            candidates.append(a[1])
        for b in points:
            if a[0] < target < b[0]:
                weight = (target - a[0]) / (b[0] - a[0])
                candidates.append((1 - weight) * a[1] + weight * b[1])
    return (min if match_quality else max)(candidates, default=np.nan)
