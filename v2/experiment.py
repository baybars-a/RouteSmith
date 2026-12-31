"""Fold orchestration, local traces, V1 check and isolated warm CPU measurements."""

from dataclasses import asdict
from time import perf_counter_ns

import numpy as np
import pandas as pd

from data.xroutebench import RESULTS
from evaluation.budget_evaluation import calibrate
from evaluation.cost_model import budgets
from evaluation.xroute_experiment import Fold, sample
from features import extract
from features.replay import counts
from models.replay import fit_heads
from v2.policy import ONE, TWO, fit, predict, predictions, tune
from v2.replay import paths


def subset(x, idx):
    return {name: v[idx] for name, v in x.items()}


def run_fold(meta, x, y, bill, blank, c, fold, smoke=False):
    va, te = fold.validation, fold.test
    label = meta.family.iloc[te[0]] if len(te) < meta.split.eq("test").sum() else "all"
    caps = budgets(bill[va], c["targets"])
    traces = {}
    settings = []
    lr = []
    for i, seed in enumerate(c["seeds"]):
        train = sample(fold.train, seed)
        models = fit(x, y, bill, train, fold.train, seed, c["router"])
        val = predictions(models, subset(x, va))
        plans = tune(val, y[va][:, [0, -1]], bill[va][:, [0, -1]], blank[va, 0], caps, c["targets"])
        if not i:
            first_models, first_plans = models, plans
        if label == "all" and not smoke:
            router = fit_heads(x["67"], y, train, fold.train, "logreg", seed, c["router"])
            rule = calibrate(
                "multi", router.predict(x["67"][va]), y[va], bill[va], bill[train].mean(0), caps
            )["25%"]
            lr.append(rule.decide(router.predict(x["67"][te])))
        scores = predictions(models, subset(x, te))
        for (target, name), plan in plans.items():
            cheap_only, direct, retry = paths(plan, val, blank[va]).T
            val_bill = ((1 - direct) * bill[va, 0] + (direct + retry) * bill[va, -1]).mean()
            val_grade = (cheap_only * y[va, 0] + (direct + retry) * y[va, -1]).mean()
            if plan.feasible != (val_bill <= caps[target] + 1e-14):
                raise AssertionError(f"Validation budget mismatch for {target} {name}")
            prob = paths(plan, scores, blank[te])
            if name in ONE and prob[:, 2].any():
                raise AssertionError("Sequential path entered one-call replay")
            key = target, name
            traces.setdefault(key, []).append(prob)
            settings.append(
                dict(
                    family_excluded=label if label != "all" else "none",
                    n_train=len(fold.train),
                    n_validation=len(va),
                    target=target,
                    policy=name,
                    seed=seed,
                    cap_1k=caps[target] * 1000,
                    validation_usd_1k=val_bill * 1000,
                    validation_quality=val_grade,
                    retry_probability=plan.retry,
                    feasible=plan.feasible,
                    **{k: v for k, v in asdict(plan.rule).items() if k != "penalties"},
                )
            )
    if len(traces) != len(caps) * (len(ONE) + len(TWO)):
        raise ValueError("Incomplete grid")
    return (
        {k: np.stack(v) for k, v in traces.items()},
        settings,
        np.array(lr),
        first_models,
        first_plans,
    )


def run_design(meta, x, y, bill, blank, c, out, private, smoke=False):
    test = Fold.make(meta).test
    designs = {}
    settings = []
    for family in [None] + sorted(meta.family.unique()):
        fold = Fold.make(meta, "family", family)
        print(
            "Fitting",
            family or "standard",
            len(fold.train),
            len(fold.validation),
            len(fold.test),
            flush=True,
        )
        traces, rows, lr, models, plans = run_fold(meta, x, y, bill, blank, c, fold, smoke)
        settings.extend(rows)
        if family is None:
            designs["standard"] = traces
            timing = (models, plans)
            logistic = lr
            designs["held_out"] = {k: np.full_like(a, np.nan) for k, a in traces.items()}
        else:
            idx = np.searchsorted(test, fold.test)
            for k, a in traces.items():
                designs["held_out"][k][:, idx] = a
    for design, record in designs.items():
        for a in record.values():
            if not np.allclose(a.sum(axis=2), 1.0) or a.min() < 0:
                raise ValueError("Incomplete or invalid path probabilities")
        np.savez_compressed(
            private / (design + ".npz"),
            **{t + "_" + k: v[:, :, 1:] for (t, k), v in record.items()},
        )
    settings = pd.DataFrame(settings)
    settings.to_csv(out / "validation_rules.csv", index=False)
    if not smoke:
        np.save(private / "lr.npy", logistic)
        reconcile(designs, logistic, meta.iloc[test], y[test], bill[test], out)
    return designs, settings, timing


def reconcile(designs, lr, meta, y, bill, out):
    old = pd.read_csv(RESULTS / "budget_results.csv").set_index(["target", "strategy"])
    fixed = pd.read_csv(RESULTS / "fixed_comparison.csv").set_index(["target", "strategy"])
    shifts = pd.read_csv(RESULTS / "generalization.csv")
    rows = []

    def compare(label, target, policy, q, b, ref):
        share = (b - bill[:, 0].mean()) / (bill[:, -1].mean() - bill[:, 0].mean())
        delta = q - (y[:, 0].mean() + share * (y[:, -1].mean() - y[:, 0].mean()))
        if label == "standard":
            np.testing.assert_allclose(
                delta, fixed.loc[(target, policy), "matched_quality_gain"], atol=1e-12, rtol=0
            )
        np.testing.assert_allclose([q, 1000 * b], [ref.quality, ref.usd_1k], atol=1e-12, rtol=0)
        rows.append(
            dict(
                population=label,
                target=target,
                policy=policy,
                quality=q,
                usd_1k=1000 * b,
                v1_quality=ref.quality,
                v1_usd_1k=ref.usd_1k,
                vs_lottery=delta if label == "standard" else None,
            )
        )

    idx = np.arange(len(meta)), lr
    compare(
        "standard", "25%", "lr_text", y[idx].mean(), bill[idx].mean(), old.loc["25%", "lr_text"]
    )
    name = "paired_gbt_text"
    for t in ("25%", "50%"):
        a = designs["standard"][t, "failure67"][:, :, 1].astype(int) * (y.shape[1] - 1)
        idx = np.arange(len(meta)), a
        compare("standard", t, name, y[idx].mean(), bill[idx].mean(), old.loc[t, name])
    for family in sorted(meta.family.unique()):
        mask = meta.family.to_numpy() == family
        field, value = ("task_name", "squad") if family == "reading" else ("family", family)
        row = shifts[
            (shifts.field == field) & (shifts.held_out == value) & (shifts.strategy == name)
        ].iloc[0]
        a = designs["held_out"]["25%", "failure67"][:, mask, 1].astype(int) * (y.shape[1] - 1)
        idx = np.flatnonzero(mask), a
        compare(family, "25%", name, y[idx].mean(), bill[idx].mean(), row)
    pd.DataFrame(rows).to_csv(out / "v1_reconciliation.csv", index=False)


def overhead(prompts, models, plans, c, out):
    fx = extract.FeatureExtractor(tokenizer_revision=c["tokenizer_revision"])
    subset_prompts = np.random.default_rng(2026).choice(prompts, size=129, replace=False)
    rows = []
    for name in ["failure4", "failure67", "gain4", "gain67", "constant67", "retry", "gain67_retry"]:
        plan = plans["25%", name]
        times = []
        for prompt in subset_prompts:
            start = perf_counter_ns()
            if plan.score:
                if plan.score.endswith("4"):
                    x = {"4": np.array([counts(prompt)])}
                else:
                    x = {"67": extract.extract_many([prompt], fx)[0]}
                scores = {plan.score: predict(models, x, plan.score)}
            else:
                scores = {}
            plan.first(scores, 1)
            times.append((perf_counter_ns() - start) / 1e6)
        rows.append(
            dict(
                stage="first",
                policy=name,
                n=len(times) - 1,
                **dict(zip(["p50_ms", "p95_ms"], np.quantile(times[1:], [0.5, 0.95]))),
            )
        )
    rng = np.random.default_rng(17)
    times = []
    for text in [" ", "example"] * 500:
        start = perf_counter_ns()
        probability = plans["25%", "retry"].after_cheap(not text.strip())
        _ = rng.random() < probability
        times.append((perf_counter_ns() - start) / 1e6)
    rows.append(
        dict(
            stage="after_cheap",
            policy="retry",
            n=len(times),
            **dict(zip(["p50_ms", "p95_ms"], np.quantile(times, [0.5, 0.95]))),
        )
    )
    pd.DataFrame(rows).to_csv(out / "local_timing.csv", index=False)
