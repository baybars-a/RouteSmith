"""Fit, calibrate, and replay on one standard or held-out population."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from data.xroutebench import Data
from evaluation.budget_evaluation import Rule, calibrate
from evaluation.cost_model import budgets, cost
from evaluation.offline_replay import lookup, oracle, shuffle, uniform
from features.extract import feature_names
from models.replay import PRIMARY, VARIANTS, ablations, fit_heads


@dataclass(frozen=True)
class Fold:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray

    @classmethod
    def make(cls, meta: pd.DataFrame, field: str = "task_name", value: str | None = None):
        withheld = meta[field].eq(value) if value else pd.Series(False, index=meta.index)
        keep = ~meta.cluster.isin(meta.loc[withheld, "cluster"])
        return cls(
            *(np.flatnonzero(meta.split.eq(k) & keep) for k in ("train", "validation")),
            np.flatnonzero(meta.split.eq("test") & (withheld if value else True)),
        )


def sample(train: np.ndarray, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).choice(train, int(0.9 * len(train)), replace=False)


def predictions(
    features: dict, y: np.ndarray, fold: Fold, seed: int, c: dict, cache: Path, ablate: bool = False
) -> dict[str, np.ndarray]:
    """Cache only numeric probabilities. The run directory fingerprints inputs and code."""
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            return dict(z)
    tr = sample(fold.train, seed)
    va = fold.validation
    rows = np.r_[va, fold.test]
    designs = ablations(features["text"]) if ablate else {k: features[v] for k, v in VARIANTS.items()}
    scores = {}
    for name, x in designs.items():
        family = "gbt" if name.startswith("gbt") else "logreg"
        model = fit_heads(x, y, tr, fold.train, family, seed, c["router"])
        scores[name] = model.predict(x[rows])
        if name == PRIMARY and cache.parent.name == "standard":
            rng = np.random.default_rng(seed)
            original = x[va]

            # Independent validation-only permutation loss, averaged over model heads.
            def loss(a):
                return np.square(model.predict(a) - y[va]).mean()

            base = loss(original)
            deltas = []
            for j in range(x.shape[1]):
                noisy = original.copy()
                losses = []
                for _ in range(5):
                    noisy[:, j] = rng.permutation(original[:, j])
                    losses.append(loss(noisy) - base)
                deltas.append(np.mean(losses))
            scores["_importance"] = np.array(deltas)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temp = cache.with_suffix(".partial.npz")
    np.savez(temp, **scores)
    temp.replace(cache)
    return scores


def policies(
    scores: dict,
    length: np.ndarray,
    y: np.ndarray,
    expense: np.ndarray,
    train_mean: np.ndarray,
    caps: dict,
    seed: int,
    ablate: bool,
):
    """Only validation targets are visible. Decisions consume scores or prompt length."""
    n = len(y)
    m = y.shape[1]
    if not ablate:
        fixed = {"cheapest": 0, "best_fixed": int(y.mean(0).argmax()), "premium": m - 1}
        fixed.update({f"fixed_{i}": i for i in range(1, m - 1)})
        for label in caps:
            for name, i in fixed.items():
                yield label, name, np.full(len(length) - n, i), None, Rule("fixed", left=i)
            yield label, "uniform", uniform(len(length) - n, m, seed), None, None
    configs = [(key, "multi", p) for key, p in scores.items() if not key.startswith("_")]
    if not ablate:
        configs.append(("length", "length", length))
        configs.extend(("paired_" + k, "pair", scores[k][:, :1]) for k in VARIANTS if k != "lr_simple")
    for name, kind, p in configs:
        rules = calibrate(kind, p[:n], y, expense, train_mean, caps)
        for label, rule in rules.items():
            a = rule.decide(p[n:])
            if kind == "multi":
                adjusted = p[n:] - rule.parameter * np.asarray(rule.penalties) if rule.penalties else p[n:]
                utility = lookup(a, adjusted)
            else:
                utility = p[n:, 0] if kind == "pair" else None
            yield label, name, a, utility, rule


def evaluate(
    d: Data,
    features: dict,
    c: dict,
    fold: Fold,
    cache: Path,
    *,
    ablate: bool = False,
    standard: bool = False,
    price_multiplier: float = 1.0,
) -> tuple:
    """Return seed x question observations, tuning records, permutations and importance."""
    va, te = fold.validation, fold.test
    price = np.array(list(c["models"].values()), float)
    base = cost(d.tokens, price, c["units"])
    price[-1] *= price_multiplier
    usd = cost(d.tokens, price, c["units"])
    caps = budgets(base[va], c["targets"])
    if not standard or ablate:
        target = f"{c['primary']:.0%}"
        caps = {target: caps[target]}
    y = d.success
    length = features["text"][np.r_[va, te], feature_names().index("c_token_count"), None]
    results = {}
    decisions = []
    permutations = []
    importance = []
    tunings = []
    folder = cache / str(price_multiplier)
    folder.mkdir(exist_ok=True, parents=True)
    for seed in c["seeds"]:
        scores = predictions(features, y, fold, seed, c, cache / f"{seed}.npz", ablate)
        if "_importance" in scores:
            importance.append(scores["_importance"])
        raw = policies(
            scores, length, y[va], usd[va], usd[sample(fold.train, seed)].mean(0), caps, seed, ablate
        )
        frozen = list(raw)
        if not ablate:
            for label, cap in caps.items():
                a = oracle(y[te], usd[te], cap)
                if a is not None:
                    frozen.append((label, "oracle", a, None, None))
        for label, name, action, pred, rule in frozen:
            shuffled = name == PRIMARY and not ablate
            if shuffled:
                draws = shuffle(action, seed + 7000, c["shuffles"])
                np.save(folder / f"mix-{label}-{seed}.npy", draws.astype(np.uint8))
            for strategy, a in [(name, action)] + ([("matched_mix", draws)] if shuffled else []):
                q = lookup(a, y[te])
                bill = lookup(a, usd[te])
                latency = lookup(a, d.seconds[te])
                if a.ndim == 2:
                    for trial, (quality, total) in enumerate(zip(q.mean(axis=1), bill.sum(axis=1))):
                        permutations.append(
                            dict(target=label, seed=seed, trial=trial, quality=quality, total_usd=total)
                        )
                    q, bill, latency = [v.mean(axis=0) for v in (q, bill, latency)]
                else:
                    decisions.append(
                        pd.DataFrame(
                            {
                                "seed": seed,
                                "target": label,
                                "strategy": strategy,
                                "question": te,
                                "selected": a.astype(np.uint8),
                                "score": pred if pred is not None else np.nan,
                                "recorded": lookup(a, d.scores[te]),
                                "usd": bill,
                                "seconds": latency,
                            }
                        )
                    )
                mix = np.bincount(a.ravel(), minlength=len(price)) / a.size
                record = results.setdefault(
                    (label, strategy),
                    {"q": [], "bill": [], "latency": [], "mix": [], "cap": caps[label]},
                )
                for k, v in zip(["q", "bill", "latency", "mix"], [q, bill, latency, mix]):
                    record[k].append(v)
                if rule is not None and strategy == name:
                    tunings.append(
                        dict(target=label, seed=seed, strategy=name, rule=json.dumps(asdict(rule)))
                    )
        pd.concat(decisions, ignore_index=True).to_parquet(
            folder / f"actions-{seed}.parquet", index=False
        )
        decisions.clear()
    pd.DataFrame(tunings).to_csv(folder / "thresholds.csv", index=False)
    return results, permutations, importance
