"""Fit on training rows, calibrate on validation, then freeze prompt-only decisions."""

from dataclasses import dataclass

import numpy as np
from lightgbm import LGBMRegressor

from evaluation.budget_evaluation import Rule, calibrate
from features.extract import feature_names
from models.replay import fit_heads

ONE = (
    "cheap",
    "premium",
    "lottery",
    "length",
    "failure4",
    "failure67",
    "gain4",
    "gain67",
    "constant67",
)
TWO = ("full_retry", "retry", "gain67_retry")
LAMBDAS = np.r_[0.0, np.geomspace(1.0, 1e6, 241)]
LENGTH = feature_names().index("c_token_count")


def fit(x, y, bill, train, permitted, seed, params):
    if not len(train) or not np.isin(train, permitted).all():
        raise ValueError("Unexpected fit rows")
    models = {}
    delta = (bill[train, -1] - bill[train, 0]) * 1e6
    quality = y[train, -1] - y[train, 0]
    models["constant"] = delta.mean() / 1e6
    for width, matrix in x.items():
        models["failure" + width] = fit_heads(
            matrix, y[:, :1], train, permitted, "gbt", seed, params
        )
        for name, target in (("quality", quality), ("bill", delta)):
            reg = LGBMRegressor(
                **{k: v for k, v in params.items() if k != "C"},
                objective="regression",
                random_state=seed,
                deterministic=True,
                force_col_wise=True,
                n_jobs=1,
                verbosity=-1,
            )
            models[name + width] = reg.fit(matrix[train], target).booster_
    return models


def predict(models, x, name):
    """No access to replay state. Width and features are determined by the fitted family."""
    if name == "length":
        return x["67"][:, [LENGTH]]
    width = "4" if name.endswith("4") else "67"
    matrix = x[width]
    if name.startswith("failure"):
        return models[name].predict(matrix, paired=True)
    gain = models["quality" + width].predict(matrix, num_threads=1)
    extra = (
        np.full(len(gain), models["constant"])
        if name == "constant67"
        else models["bill" + width].predict(matrix, num_threads=1) / 1e6
    )
    return np.column_stack([gain, extra])


def predictions(models, x):
    return {name: predict(models, x, name) for name in ONE[3:]}


@dataclass(frozen=True)
class Plan:
    score: str
    rule: Rule
    retry: float = 0.0
    feasible: bool = True

    def first(self, scores, n):
        """Return premium-first probabilities. Ties in net gain go to cheap."""
        if self.rule.kind == "lottery":
            return np.full(n, self.rule.parameter)
        if self.rule.kind == "fixed":
            return np.full(n, float(self.rule.left))
        values = scores[self.score]
        if self.rule.kind == "gain":
            return (values[:, 0] - self.rule.parameter * values[:, 1] > 0).astype(float)
        return self.rule.decide(values).astype(float)

    def after_cheap(self, returned_blank):
        return self.retry * returned_blank


def fixed(i):
    return Rule("fixed", left=i)


def fraction(cap, base, additional, eligible):
    """All bills are means over original requests, including ineligible requests."""
    if cap < base - 1e-15:
        return 0.0, False
    if not eligible:
        return 0.0, True
    if additional == 0:
        return 1.0, True
    return float(np.clip((cap - base) / additional, 0.0, 1.0)), True


def gain_grid(name, scores, y, bill, cheap_blank, caps, optional):
    rules = [Rule("gain", v) for v in LAMBDAS] + [fixed(0), fixed(1)]
    first = np.stack([Plan(name, r).first(scores, len(y)).astype(bool) for r in rules])
    eligible = ~first & cheap_blank
    base_q, base_b, extra_q, extra_b = [
        a.mean(axis=1)
        for a in (
            np.where(first, y[:, 1], y[:, 0]),
            np.where(first, bill[:, 1], bill[:, 0]),
            eligible * (y[:, 1] - y[:, 0]),
            eligible * bill[:, 1],
        )
    ]
    any_blank = eligible.any(axis=1)
    for label, cap in caps.items():
        possible = []
        for j, r in enumerate(rules):
            p, ok = fraction(cap, base_b[j], extra_b[j], any_blank[j])
            if not ok:
                continue
            for rate in [0.0, p] if optional and p else [0.0]:
                possible.append(
                    (
                        base_q[j] + rate * extra_q[j],
                        base_b[j] + rate * extra_b[j],
                        Plan(name, r, rate),
                    )
                )
        if not possible:
            raise ValueError(f"No feasible validation choice for {label}")
        yield label, max(possible, key=lambda a: (a[0], -a[1]))[2]


def tune(scores, y, bill, cheap_blank, caps, targets):
    """Accept validation data only, with columns cheap and premium."""
    plans = {}
    low, high = bill.mean(axis=0)
    additional = (cheap_blank * bill[:, 1]).mean()
    shares = {f"{v:.0%}": v for v in targets} | {"open": 1.0}
    for label, cap in caps.items():
        p, ok = fraction(cap, low, additional, cheap_blank.any())
        plans[label, "cheap"] = Plan("", fixed(0), feasible=ok)
        plans[label, "premium"] = Plan("", fixed(1), feasible=high <= cap + 1e-15)
        plans[label, "lottery"] = Plan("", Rule("lottery", shares[label]))
        plans[label, "full_retry"] = Plan("", fixed(0), 1.0, low + additional <= cap + 1e-15)
        plans[label, "retry"] = Plan("", fixed(0), p, ok)
    for name in ["length", "failure4", "failure67"]:
        kind = "length" if name == "length" else "pair"
        for label, rule in calibrate(kind, scores[name], y, bill, None, caps).items():
            plans[label, name] = Plan(name, rule)
    for name in ("gain4", "gain67", "constant67", "gain67_retry"):
        for label, plan in gain_grid(
            name.split("_")[0], scores, y, bill, cheap_blank, caps, name.endswith("_retry")
        ):
            plans[label, name] = plan
    return plans
