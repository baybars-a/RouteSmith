"""Resample clusters of prompts jointly across arms, after averaging router seeds."""

from __future__ import annotations

import numpy as np


def weights(groups: np.ndarray, n: int, seed: int) -> np.ndarray:
    _, inverse = np.unique(groups, return_inverse=True)
    k = int(inverse.max()) + 1
    draws = np.random.default_rng(seed).integers(k, size=(n, k), dtype=np.int32)
    counts = np.stack([np.bincount(row, minlength=k) for row in draws])[:, inverse]
    return counts / counts.sum(axis=1, keepdims=True)


def interval(samples: np.ndarray) -> tuple:
    return tuple(np.quantile(samples, [0.025, 0.975], axis=0))


def paired_summary(samples: dict, primary: str) -> dict:
    results = {}
    for name, (quality, cost) in samples.items():
        dq = samples[primary][0] - quality
        dc = samples[primary][1] - cost
        results[name] = {"quality_ci": interval(dq), "usd_per_1000_ci": interval(dc)}
    return results
