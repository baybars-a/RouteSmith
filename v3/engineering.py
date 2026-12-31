"""Frozen replay across isolated folds and simulated orders."""

from dataclasses import dataclass
from time import perf_counter_ns
import numpy as np
import pandas as pd

from evaluation.xroute_experiment import Fold
from v3.controller import (
    GATES,
    RETRY,
    TIME,
    BUDGET,
    NO_ESTIMATE,
    decide,
    estimate,
    resample_streams,
    stream,
)
from v3.inputs import C, TRACES, V2, deadlines, interval, panel

STATIC = ("cheap", "failure67", "gain4", "full_retry", "retry")
ARMS = STATIC + GATES
VALUES = ("on_time", "eventual", "usd_1k")


@dataclass
class Workload:
    meta: pd.DataFrame
    y: np.ndarray
    bill: np.ndarray
    t: np.ndarray
    blank: np.ndarray
    actions: dict
    gate: object
    retry_probability: float
    n_validation: int
    n_blanks: int


def workloads():
    meta, y, b, t, z = panel()
    vm, _, vb, vt, vz = panel("validation")
    all_meta = pd.read_parquet(TRACES / "questions.parquet")
    rules = pd.read_csv(V2 / "validation_rules.csv", float_precision="round_trip")
    for family in ["none"] + C["families"]:
        fold = Fold.make(all_meta, "family", None if family == "none" else family)
        va = np.flatnonzero(vm.qid.isin(all_meta.qid.iloc[fold.validation]))
        te = np.flatnonzero(meta.qid.isin(all_meta.qid.iloc[fold.test]))
        kind = "standard" if family == "none" else "held_out"
        with np.load(TRACES / (kind + ".npz")) as traces:
            for target in C["targets"]:
                r = rules[
                    (rules.family_excluded == family)
                    & (rules.target == target)
                    & (rules.policy == "retry")
                ]
                cap = r.cap_1k.iloc[0] / 1000
                val = vb[va]
                low, high = val.mean(0)
                fraction = float(target.rstrip("%")) / 100
                np.testing.assert_allclose(cap, low + (high - low) * fraction, rtol=0, atol=1e-15)
                if not r.n_validation.eq(len(va)).all():
                    raise ValueError("Holdout calibration mismatch")
                g = estimate(cap, vz[va], vt[va, 1], vb[va, 1])
                p = float(r.retry_probability.iloc[0])
                actions = {}
                for name in STATIC:
                    a = traces[target + "_" + name][:, te]
                    if name == "retry":
                        np.testing.assert_allclose(
                            a[:, :, 1], np.broadcast_to(z[te] * p, a[:, :, 1].shape)
                        )
                        draws = np.array(
                            [
                                np.random.default_rng([s, 2]).random(len(meta))[te]
                                for s in C["seeds"]
                            ]
                        )
                        actions[name] = 2 * (draws < a[:, :, 1]).astype(np.int8)
                    else:
                        if not np.isin(a, [0, 1]).all():
                            raise ValueError("Unexpected fractional action")
                        actions[name] = (a[:, :, 0] + 2 * a[:, :, 1]).astype(np.int8)
                yield (
                    family,
                    target,
                    Workload(
                        meta.iloc[te].reset_index(drop=True),
                        y[te],
                        b[te],
                        t[te],
                        z[te],
                        actions,
                        g,
                        p,
                        len(va),
                        int(vz[va].sum()),
                    ),
                )


def orders(meta):
    perm = np.stack([np.random.default_rng([s, 300]).permutation(len(meta)) for s in C["seeds"]])
    yield "shuffled", perm
    if meta.family.nunique() > 1:
        family = meta.family.map({f: j for j, f in enumerate(C["families"])}).to_numpy()
        for sign, label in [(1, "forward"), (-1, "reverse")]:
            yield label, np.stack([o[np.argsort(sign * family[o], kind="stable")] for o in perm])


def evaluate(w, idx, path, reason, D):
    final = (path != 0).astype(int)
    retry = path == 2
    grade = w.y[idx, final]
    time = w.t[idx, final] + retry * w.t[idx, 0]
    bill = w.bill[idx, final] + retry * w.bill[idx, 0]
    excess = np.cumsum(bill - w.gate.cap)
    recovered = retry & (grade == 1) & (w.y[idx, 0] == 0)
    return dict(
        n=len(idx),
        on_time=(grade * (time <= D)).mean(),
        eventual=grade.mean(),
        usd_1k=1000 * bill.mean(),
        deviation_1k=1000 * (bill.mean() - w.gate.cap),
        final_excess_usd=max(0.0, excess[-1]),
        peak_excess_usd=max(0.0, excess.max()),
        p95_s=np.quantile(time, 0.95, method="inverted_cdf"),
        attempts=len(idx) + retry.sum(),
        retried=retry.sum(),
        recovered=recovered.sum(),
        recovered_on_time=(recovered & (time <= D)).sum(),
        skipped_time=(reason == TIME).sum(),
        skipped_budget=(reason == BUDGET).sum(),
        skipped_no_estimate=(reason == NO_ESTIMATE).sum(),
        skipped_coin=(reason == 6).sum(),
        skipped_one_call=(reason == 7).sum(),
    )


def run_order(w, order, D, name):
    if name in GATES:
        g = w.gate
        reason, room = stream(
            order, w.blank, w.t[:, 0], w.bill, g.cap, g.seconds, g.usd, D, GATES.index(name)
        )
        yield 2 * (reason == RETRY).astype(np.int8), reason, room
    else:
        for p in w.actions[name]:
            path = p[order]
            reason = np.where((path == 0) & w.blank[order], 6 if name == "retry" else 7, 0)
            yield path, reason, None


def examples(w, order, D, path, reason, room):
    """Return rounded, non-identifying explanations. Selection is hindsight only."""
    success = w.y[order, 1] == 1
    for label, eligible in [
        ("missed_recovery", (reason >= TIME) & success & (w.t[order].sum(1) <= D)),
        ("unnecessary_retry", (path == 2) & ~success),
    ]:
        indices = np.flatnonzero(eligible)
        if not len(indices):
            continue
        k = (
            indices[0]
            if label == "missed_recovery"
            else indices[w.bill[order[indices], 1].argmax()]
        )
        i = order[k]
        yield dict(
            case=label,
            deadline_s=D,
            observed_blank=True,
            elapsed_s=round(w.t[i, 0], 3),
            room_micro_usd=round(room[k] * 1e6, 2),
            estimate_s=round(w.gate.seconds, 4),
            estimate_micro_usd=round(w.gate.usd * 1e6, 2),
            decision={TIME: "skip_time", BUDGET: "skip_budget", RETRY: "retry"}[int(reason[k])],
            hindsight_premium_s=round(w.t[i, 1], 3),
            hindsight_premium_micro_usd=round(w.bill[i, 1] * 1e6, 2),
            hindsight_full=bool(success[k]),
        )


def order_metrics(w, perms, key, cases):
    rows = []
    masks = {"all": np.ones(len(w.meta), bool)}
    if key["excluded"] == "none":
        masks.update({f: w.meta.family.eq(f).to_numpy() for f in C["families"]})
    for seed, order in zip(C["seeds"], perms):
        for label, D in deadlines():
            for name in ARMS:
                samples = {f: [] for f in masks}
                for path, reason, room in run_order(w, order, D, name):
                    if (
                        key["excluded"] == "none"
                        and key["target"] == "25%"
                        and key["order"] == "shuffled"
                        and seed == C["seeds"][0]
                        and name == "controller"
                        and np.isfinite(D)
                    ):
                        for case in examples(w, order, D, path, reason, room):
                            cases.setdefault(case["case"], case)
                    for f, mask in masks.items():
                        use = mask[order]
                        samples[f].append(evaluate(w, order[use], path[use], reason[use], D))
                for f, sample in samples.items():
                    avg = {k: np.mean([r[k] for r in sample]) for k in sample[0]}
                    rows.append(
                        key
                        | dict(
                            deadline=label,
                            order_seed=seed,
                            policy=name,
                            breakdown=f,
                            cap_1k=w.gate.cap * 1000,
                        )
                        | avg
                    )
    return rows


def cluster_draws(w, nboot):
    _, inv = np.unique(w.meta.cluster, return_inverse=True)
    k = int(inv.max() + 1)
    rng = np.random.default_rng(C["seed"])
    counts = np.array(
        [np.bincount(rng.integers(k, size=k, dtype=np.int32), minlength=k) for _ in range(nboot)],
        dtype=np.int32,
    )
    return counts, inv


def fixed_draws(w, counts, inv):
    # Order-invariant outcomes only. Stateful outcomes are computed separately.
    valid = []
    for name in STATIC:
        a = w.actions[name]
        final = (a != 0).astype(int)
        idx = np.arange(len(w.meta)), final
        grade = w.y[idx]
        bill = w.bill[idx] + (a == 2) * w.bill[:, 0]
        times = w.t[idx] + (a == 2) * w.t[:, 0]
        for _, D in deadlines():
            valid.extend([(grade * (times <= D)).mean(0), grade.mean(0), 1000 * bill.mean(0)])
    mass = counts[:, inv].astype(float)
    mass /= mass.sum(axis=1, keepdims=True)
    scores = (mass @ np.stack(valid, axis=1)).reshape(len(counts), len(STATIC), len(deadlines()), 3)
    return {k: scores[:, i] for i, k in enumerate(STATIC)}


def draws(w, perms, counts, inv, fixed):
    g = w.gate
    # The kernel returns changes relative to paying for cheap on every arrival.
    diff = resample_streams(
        perms,
        counts,
        inv,
        w.blank,
        w.t[:, 0],
        w.bill,
        g.cap,
        g.seconds,
        g.usd,
        np.array([D for _, D in deadlines()]),
        w.y,
        w.t[:, 1],
    )
    return fixed | {name: fixed["cheap"] + diff[:, j] for j, name in enumerate(GATES)}


def comparisons(key, rows, sim):
    totals = pd.DataFrame(rows).query("breakdown=='all'")
    for j, (label, _) in enumerate(deadlines()):
        scores = totals[totals.deadline == label].groupby("policy")[list(VALUES)].mean()
        for control in ARMS:
            if control == "controller":
                continue
            point = scores.loc["controller"] - scores.loc[control]
            delta = sim["controller"][:, j] - sim[control][:, j]
            row = key | dict(deadline=label, control=control, draws=len(delta))
            for k, name in enumerate(VALUES):
                row[name] = point[name]
                row[name + "_lo"], row[name + "_hi"] = interval(delta[:, k])
            yield row


def overhead(w):
    g = w.gate
    args = (True, 1.0, g.cap, 8.0, g.seconds, g.usd, True, True)
    decide(*args)
    runs = []
    for _ in range(1000):
        start = perf_counter_ns()
        decide(*args)
        runs.append(perf_counter_ns() - start)
    return dict(warm_calls=len(runs), median_ns=np.median(runs), p95_ns=np.quantile(runs, 0.95))


def experiment(out):
    all_rows, contrasts, cases, cal = [], [], {}, []
    for family, target, w in workloads():
        print("Exploratory replay", family, target, flush=True)
        cal.append(
            dict(
                excluded=family,
                target=target,
                cap_1k=w.gate.cap * 1000,
                validation=w.n_validation,
                blanks=w.n_blanks,
                estimate_premium_s=w.gate.seconds,
                estimate_premium_usd=w.gate.usd,
                v2_retry_probability=w.retry_probability,
            )
        )
        if len(cal) == 1:
            timing = overhead(w)
        counts, inv = cluster_draws(w, C["draws"])
        fixed = fixed_draws(w, counts, inv)
        for design, perms in orders(w.meta):
            key = dict(excluded=family, target=target, order=design)
            rows = order_metrics(w, perms, key, cases)
            all_rows.extend(rows)
            sim = draws(w, perms, counts, inv, fixed)
            contrasts.extend(comparisons(key, rows, sim))
    full = pd.DataFrame(all_rows)
    fields = ["excluded", "target", "order", "breakdown", "deadline", "policy"]
    grouped = full.drop(columns="order_seed").groupby(fields, sort=False)
    summary = (
        grouped.mean()
        .join(
            grouped[["on_time", "eventual", "usd_1k", "peak_excess_usd"]]
            .std()
            .add_suffix("_order_sd")
        )
        .reset_index()
    )
    for name, frame in dict(
        calibration=cal, orders=full, metrics=summary, paired=contrasts, cases=list(cases.values())
    ).items():
        pd.DataFrame(frame).to_csv(out / (name + ".csv"), index=False, float_format="%.15g")
    return timing
