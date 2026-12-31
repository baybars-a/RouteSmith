"""A replay path is cheap alone, premium alone or cheap followed by premium."""

from dataclasses import dataclass

import numpy as np


def paths(plan, scores, blank, seed=None):
    n = len(blank)
    first = plan.first(scores, n)
    if seed is not None:
        rng = np.random.default_rng([seed, 1])
        first = (rng.random(n) < first).astype(float)
    retry = np.zeros(n)
    if plan.retry:
        cheap = first < 1
        retry[cheap] = plan.after_cheap(blank[cheap, 0])
        if seed is not None:
            retry = (np.random.default_rng([seed, 2]).random(n) < retry).astype(float)
    return np.column_stack([(1 - first) * (1 - retry), first, (1 - first) * retry])


@dataclass
class Outcomes:
    quality: np.ndarray
    usd: np.ndarray
    seconds: np.ndarray
    blank: np.ndarray

    def __post_init__(self):
        def final(x):
            return x[:, [0, 1, 1]]

        def charged(x):
            return np.column_stack([x, x.sum(axis=1)])

        self.y = final(self.quality)
        self.bill = charged(self.usd) * 1000
        self.time = charged(self.seconds)
        self.residual = final(self.blank)
        self.recovered = (self.quality[:, 1] > self.quality[:, 0]) & self.blank[:, 0]
        self.order = self.time.ravel().argsort(kind="stable")
        self.sorted_time = self.time.ravel()[self.order]

    def quantiles(self, prob):
        mass = np.cumsum(prob.ravel()[self.order])
        return self.sorted_time[np.searchsorted(mass, mass[-1] * np.array([0.5, 0.95]))]

    def values(self, prob):
        return np.column_stack([(prob * z).sum(axis=1) for z in (self.y, self.bill, self.time)])

    def summary(self, prob):
        p50, p95 = self.quantiles(prob)
        q, b, t = self.values(prob).mean(axis=0)
        return dict(
            quality=q,
            usd_1k=b,
            mean_s=t,
            p50_s=p50,
            p95_s=p95,
            premium_first=prob[:, 1].mean(),
            calls_1k=1000 * (1 + prob[:, 2].mean()),
            escalation=prob[:, 2].mean(),
            residual_blanks=(prob * self.residual).sum(),
            recovered=(prob[:, 2] * self.recovered).sum(),
            full_credit=q * len(prob),
        )
