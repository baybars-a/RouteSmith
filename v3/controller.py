"""Only the blank, elapsed time and ledger are visible at the retry decision."""

from dataclasses import dataclass
import numpy as np

try:
    from numba import njit
except ImportError:
    # Lightweight CI can exercise the same functions on tiny synthetic streams.
    def njit(func):
        return func


KEEP, RETRY, TIME, BUDGET, NO_ESTIMATE = range(5)
GATES = ("controller", "time_only", "budget_only")


@dataclass(frozen=True)
class Estimate:
    cap: float
    seconds: float
    usd: float


def estimate(cap, validation_blank, premium_time, premium_bill):
    if not validation_blank.any():
        return Estimate(cap, np.nan, np.nan)
    return Estimate(
        cap,
        float(np.median(premium_time[validation_blank])),
        float(premium_bill[validation_blank].mean()),
    )


@njit
def decide(blank, elapsed, remaining, deadline, seconds, usd, time_gate, budget_gate):
    if not blank:
        return KEEP
    if not np.isfinite(seconds) or not np.isfinite(usd):
        return NO_ESTIMATE
    if time_gate and elapsed + seconds > deadline:
        return TIME
    if budget_gate and usd > remaining + 1e-12:
        return BUDGET
    return RETRY


@njit
def stream(order, blank, elapsed, charges, cap, seconds, usd, deadline, mode):
    """Replay driver. Access the second charge only after the action."""
    paid = 0.0
    actions = np.zeros(len(order), np.int8)
    available = np.empty(len(order))
    for k, i in enumerate(order):
        paid += charges[i, 0]
        available[k] = (k + 1) * cap - paid
        action = decide(
            blank[i], elapsed[i], available[k], deadline, seconds, usd, mode != 2, mode != 1
        )
        actions[k] = action
        if action == RETRY:
            paid += charges[i, 1]
    return actions, available


@njit
def resample_streams(
    orders, counts, group, blank, elapsed, charges, cap, seconds, usd, limits, y, second_time
):
    """Restart each ledger for each draw, order and gate. No scores reach decide."""
    nboot = len(counts)
    out = np.zeros((nboot, 3, len(limits), 3))
    for d in range(nboot):
        total = 0
        for order in orders:
            paid = np.zeros((3, len(limits)))
            n = 0
            mandatory = 0.0
            for i in order:
                copies = counts[d, group[i]]
                if copies == 0:
                    continue
                # All arms pay the same mandatory bill. Avoid per-deadline work
                # until a blank makes an escalation possible.
                if not blank[i]:
                    n += copies
                    mandatory += copies * charges[i, 0]
                    continue
                for _ in range(copies):
                    n += 1
                    mandatory += charges[i, 0]
                    for m in range(3):
                        for j, D in enumerate(limits):
                            room = n * cap - mandatory - paid[m, j]
                            action = decide(True, elapsed[i], room, D, seconds, usd, m != 2, m != 1)
                            if action == RETRY:
                                paid[m, j] += charges[i, 1]
                                out[d, m, j, 0] += y[i, 1] * (elapsed[i] + second_time[i] <= D) - y[
                                    i, 0
                                ] * (elapsed[i] <= D)
                                out[d, m, j, 1] += y[i, 1] - y[i, 0]
                                out[d, m, j, 2] += 1000 * charges[i, 1]
            total += n
        out[d] /= total
    return out
