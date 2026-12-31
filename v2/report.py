"""Frozen comparisons and, separately, retrospective spend interpolation."""

import numpy as np
import pandas as pd

from evaluation.statistical_analysis import weights
from v2.policy import ONE, TWO
from v2.replay import Outcomes

METRICS = ["quality", "usd_1k", "mean_s"]
CONTRASTS = [
    ("gain67", "failure67"),
    ("gain67", "gain4"),
    ("failure67", "failure4"),
    ("gain67", "constant67"),
    ("gain67", "lottery"),
    ("failure67", "lottery"),
    ("gain67", "length"),
    ("gain67_retry", "retry"),
    ("retry", "failure67"),
    ("retry", "gain67"),
    ("full_retry", "cheap"),
    ("full_retry", "premium"),
    ("gain67_retry", "gain67"),
    ("gain67_retry", "full_retry"),
]


def tier(name):
    if name in ONE:
        return "one_call"
    if name in TWO:
        return "sequential"
    raise ValueError(name)


def decision_table(metrics, allowance):
    names = ONE if allowance == "one_call" else TWO
    eligible = metrics[metrics.policy.isin(names) & (metrics.allowance == allowance)].copy()
    eligible = eligible[eligible.target.isin(["25%", "50%"]) & (eligible.family == "all")]
    eligible["over_target"] = eligible.deviation_1k > 0
    eligible["material_miss"] = eligible.deviation_1k.abs() > 0.05 * eligible.cap_1k
    eligible["quality_rank_within_allowance"] = (
        eligible[eligible.feasible]
        .groupby(["design", "target"])
        .quality.rank(ascending=False, method="min")
    )
    return eligible[
        [
            "design",
            "allowance",
            "target",
            "policy",
            "feasible",
            "quality_rank_within_allowance",
            "quality",
            "quality_lo",
            "quality_hi",
            "macro",
            "usd_1k",
            "cap_1k",
            "deviation_1k",
            "over_target",
            "material_miss",
            "calls_1k",
            "mean_s",
            "p50_s",
            "p95_s",
        ]
    ]


def intervals(samples):
    lo, hi = np.quantile(samples[1:], [0.025, 0.975], axis=0)
    return {
        name + suffix: v
        for suffix, values in [("", samples[0]), ("_lo", lo), ("_hi", hi)]
        for name, v in zip(METRICS, values)
    }


def segment(reference, left, right):
    gap = right[:, 1] - left[:, 1]
    share = np.divide(
        reference[:, 1] - left[:, 1], gap, out=np.full(len(gap), np.nan), where=np.abs(gap) > 1e-12
    )
    share[(share < -1e-10) | (share > 1 + 1e-10)] = np.nan
    share = share.clip(0, 1)
    mixture = left + (right - left) * share[:, None]
    return share, mixture


def bracket(reference, points, draws):
    """Choose endpoints by cost distance only, before resampling."""
    costs = {k: draws[k][0, 1] for k in points}
    below = [k for k, v in costs.items() if v <= reference]
    above = [k for k, v in costs.items() if v > reference]
    if not above:
        above = [k for k, v in costs.items() if v >= reference]
        below = [k for k, v in costs.items() if v < reference]
    if below and above:
        return max(below, key=costs.get), min(above, key=costs.get)
    return min(points, key=costs.get), max(points, key=costs.get)


def matched(draws, probs, obs, design, targets):
    for t in targets:
        cheap, premium, full = (t, "cheap"), (t, "premium"), (t, "full_retry")
        for anchor, arms in {
            "failure67": ["lottery", "full_retry", "gain67", "failure4", "gain67_retry"],
            "gain67": ["lottery", "full_retry", "failure67", "gain4", "constant67", "gain67_retry"],
            "retry": ["gain67_retry", "gain67", "failure67"],
            "gain67_retry": ["full_retry", "gain67", "failure67"],
        }.items():
            ref = (t, anchor)
            for arm in arms:
                if arm in ("lottery", "full_retry"):
                    left, right = cheap, premium if arm == "lottery" else full
                else:
                    points = [(s, arm) for s in targets] + [cheap, premium]
                    left, right = bracket(draws[ref][0, 1], points, draws)
                share, mix = segment(draws[ref], draws[left], draws[right])
                valid = np.isfinite(share)
                row = dict(
                    design=design,
                    target=t,
                    reference=anchor,
                    interpolated=arm,
                    left="/".join(left),
                    right="/".join(right),
                    right_share=share[0],
                    ref_quality=draws[ref][0, 0],
                    usd_1k=draws[ref][0, 1],
                    supported=valid[0],
                    valid_draws=valid[1:].sum(),
                    draws=len(valid) - 1,
                )
                if valid[0]:
                    path = (1 - share[0]) * probs[left] + share[0] * probs[right]
                    summary = obs.summary(path)
                    delta = mix - draws[ref]
                    row.update(
                        mix_quality=mix[0, 0],
                        mix_mean_s=mix[0, 2],
                        mix_p50_s=summary["p50_s"],
                        mix_p95_s=summary["p95_s"],
                        mix_calls_1k=summary["calls_1k"],
                        delta_p95_s=summary["p95_s"] - obs.quantiles(probs[ref])[1],
                        delta_quality=delta[0, 0],
                        delta_mean_s=delta[0, 2],
                    )
                    if valid.all():
                        for j, name in [(0, "quality"), (2, "mean_s")]:
                            row["delta_" + name + "_lo"], row["delta_" + name + "_hi"] = (
                                np.quantile(delta[1:, j], [0.025, 0.975])
                            )
                yield row


def decompose(obs, probs, design, targets):
    cheap, premium = obs.quality.T
    for t in targets:
        tree = obs.values(probs[t, "failure67"])
        p = (tree[:, 1].mean() - obs.bill[:, 0].mean()) / (
            obs.bill[:, 1].mean() - obs.bill[:, 0].mean()
        )
        for name, rate in [("cheap", 0.0), ("matched_lottery", p)]:
            diff = tree[:, 0] - cheap - rate * (premium - cheap)
            for group, mask in [("blank", obs.blank[:, 0]), ("nonblank", ~obs.blank[:, 0])]:
                yield dict(
                    design=design,
                    target=t,
                    reference=name,
                    group=group,
                    n=mask.sum(),
                    weight=mask.mean(),
                    global_premium=rate,
                    tree_full=tree[mask, 0].sum(),
                    reference_full=(tree[mask, 0] - diff[mask]).sum(),
                    contribution=diff[mask].sum() / len(mask),
                    overall=diff.mean(),
                )


def seeded(prob, seed):
    """Draw a first choice and a separate conditional escalation coin per question."""
    first = np.random.default_rng([seed, 1]).random(len(prob)) < prob[:, 1]
    cond = np.divide(prob[:, 2], 1 - prob[:, 1], out=np.zeros(len(prob)), where=prob[:, 1] < 1)
    retry = ~first & (np.random.default_rng([seed, 2]).random(len(prob)) < cond)
    return np.column_stack([~first & ~retry, first, retry]).astype(float)


def tabulate(designs, settings, meta, y, bill, seconds, blank, c, out):
    targets = [f"{v:.0%}" for v in c["targets"]] + ["open"]
    families = sorted(meta.family.unique())
    rules = settings.groupby(["family_excluded", "target", "policy"]).agg(
        cap=("cap_1k", "first"), feasible=("feasible", "all")
    )
    results, contrasts, seed_rows, matches, groups = [], [], [], [], []
    for family in ["all"] + families:
        mask = np.ones(len(meta), bool) if family == "all" else meta.family.eq(family).to_numpy()
        subset = meta[mask]
        obs = Outcomes(*(z[mask][:, [0, -1]] for z in (y, bill, seconds, blank)))
        w = weights(subset.cluster.to_numpy(), c["bootstrap"], c["split_seed"])
        task_weight = (
            1
            / subset.groupby("task_name").qid.transform("size").to_numpy()
            / subset.task_name.nunique()
        )
        for design, record in designs.items():
            probs = {k: v[:, mask].mean(axis=0) for k, v in record.items()}
            values = np.column_stack([obs.values(prob) for prob in probs.values()])
            boot = np.vstack([values.mean(axis=0), w @ values]).reshape(len(w) + 1, len(probs), 3)
            draws = {k: boot[:, i] for i, k in enumerate(probs)}
            for i, ((t, name), prob) in enumerate(probs.items()):
                info = dict(
                    design=design, family=family, target=t, policy=name, allowance=tier(name)
                )
                if design == "standard":
                    cap, ok = rules.loc[("none", t, name)]
                else:
                    current = families if family == "all" else [family]
                    cap = sum(
                        rules.loc[(f, t, name), "cap"] * subset.family.eq(f).mean() for f in current
                    )
                    ok = all(rules.loc[(f, t, name), "feasible"] for f in current)
                if not np.isfinite(cap):
                    cap = np.nan
                runs = record[t, name][:, mask]
                means = np.array([obs.values(r).mean(0) for r in runs])
                sd = means.std(0, ddof=1)
                summary = obs.summary(prob)
                results.append(
                    info
                    | dict(
                        n=len(subset),
                        feasible=ok,
                        cap_1k=cap,
                        deviation_1k=summary["usd_1k"] - cap,
                        macro=task_weight @ values[:, 3 * i],
                        seed_quality_sd=sd[0],
                        seed_usd_1k_sd=sd[1],
                        seed_mean_s_sd=sd[2],
                    )
                    | summary
                    | intervals(draws[t, name])
                )
                if family == "all":
                    for seed, path in zip(c["seeds"], runs):
                        for mode, v in [("expected", path), ("realized", seeded(path, seed))]:
                            seed_rows.append(info | dict(mode=mode, seed=seed) | obs.summary(v))
            for t in targets:
                for a, b in CONTRASTS:
                    delta = draws[t, a] - draws[t, b]
                    contrasts.append(
                        dict(
                            design=design,
                            family=family,
                            target=t,
                            policy=a,
                            control=b,
                            delta_p95_s=obs.quantiles(probs[t, a])[1]
                            - obs.quantiles(probs[t, b])[1],
                        )
                        | intervals(delta)
                    )
            if family == "all":
                matches.extend(matched(draws, probs, obs, design, targets))
                groups.extend(decompose(obs, probs, design, targets))
        del w
    metrics = pd.DataFrame(results)
    decisions = pd.concat([decision_table(metrics, k) for k in ["one_call", "sequential"]])
    for filename, rows in dict(
        metrics=metrics,
        contrasts=contrasts,
        seeds=seed_rows,
        matched=matches,
        decomposition=groups,
        decisions=decisions,
    ).items():
        pd.DataFrame(rows).to_csv(out / (filename + ".csv"), index=False, float_format="%.14g")
