"""Historical replay, independent of provider overrides in evaluation.cost."""

import numpy as np


def cost(tokens: np.ndarray, prices: np.ndarray, units: str = "USD per million tokens") -> np.ndarray:
    tokens, prices = np.asarray(tokens), np.asarray(prices)
    if units != "USD per million tokens" or prices.shape != tokens.shape[-2:] or prices.shape[-1] != 2:
        raise ValueError("Expected model x (input, output) prices in USD per million tokens")
    if (
        not np.isfinite(prices).all()
        or (prices < 0).any()
        or tokens.dtype.kind not in "iu"
        or (tokens < 0).any()
    ):
        raise ValueError("Invalid rates or token counts")
    return (tokens * prices).sum(axis=-1) / 1_000_000


def budgets(validation: np.ndarray, targets: list[float]) -> dict[str, float]:
    low, high = validation.mean(axis=0)[[0, -1]]
    if high <= low:
        raise ValueError("Expected premium spend above cheapest")
    return {f"{t:.0%}": float(low + t * (high - low)) for t in targets} | {"open": float("inf")}
