"""Tabulate frozen predictions. The frontier is descriptive, never fed back into fitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data.xroutebench import dump
from evaluation.budget_evaluation import mixture, pareto
from evaluation.statistical_analysis import interval, paired_summary, weights
from models.replay import PRIMARY


def table(records: dict, meta: pd.DataFrame, c: dict, *, reference: dict | None = None) -> tuple:
    """Per-question cluster bootstrap, paired over the full strategy matrix."""
    w = weights(meta.cluster.to_numpy(), c["bootstrap"], c["split_seed"])
    tasks = meta.task_name.to_numpy()
    masks = {t: tasks == t for t in sorted(set(tasks))}
    binary = meta.metric.to_numpy() != "f1_score"
    rows = []
    by_task = []
    samples = {}
    seed_rows = []
    for (target, name), r in records.items():
        quality = np.array(r["q"])
        costs = np.array(r["bill"]) * 1000
        seconds = np.array(r["latency"])
        q, b, s = quality.mean(0), costs.mean(0), seconds.mean(0)
        boot_q, boot_c, boot_s = (w @ np.column_stack((q, b, s))).T
        samples.setdefault(target, {})[name] = (boot_q, boot_c)
        low, high = interval(boot_q)
        lo, hi = interval(boot_c)
        sl, sh = interval(boot_s)
        cap = r["cap"] * 1000
        row = dict(
            target=target,
            strategy=name,
            n=len(q),
            quality=q.mean(),
            q_lo=low,
            q_hi=high,
            macro=np.mean([q[mask].mean() for mask in masks.values()]),
            binary_tasks=q[binary].mean() if binary.any() else np.nan,
            seed_sd=quality.mean(1).std(ddof=1),
            seed_cost_sd=costs.mean(1).std(ddof=1),
            total_usd=b.sum() / 1000,
            mean_usd=b.mean() / 1000,
            usd_1k=b.mean(),
            usd_lo=lo,
            usd_hi=hi,
            usd_success=b.sum() / 1000 / q.sum() if q.sum() else np.nan,
            cap_1k=cap if np.isfinite(cap) else np.nan,
            deviation_1k=b.mean() - cap if np.isfinite(cap) else np.nan,
            historical_seconds=s.mean(),
            seconds_lo=sl,
            seconds_hi=sh,
        )
        for i, v in enumerate(np.mean(r["mix"], axis=0)):
            row[f"share_{i}"] = v
        for fixed in ["cheapest", "premium", "best_fixed"] + [
            f"fixed_{i}" for i in range(1, len(c["models"]) - 1)
        ]:
            if (target, fixed) in records:
                row[f"saving_vs_{fixed}"] = 1 - b.mean() / 1000 / np.mean(
                    records[target, fixed]["bill"]
                )
        if reference is not None:
            ref = reference[target, name]
            dq = q - np.mean(ref["q"], axis=0)
            dc = b - 1000 * np.mean(ref["bill"], axis=0)
            dq_boot, dc_boot = (w @ np.column_stack((dq, dc))).T
            row.update(
                standard_quality=q.mean() - dq.mean(),
                standard_usd_1k=b.mean() - dc.mean(),
                delta_quality=dq.mean(),
                delta_usd_1k=dc.mean(),
            )
            row["dq_lo"], row["dq_hi"] = interval(dq_boot)
            row["dc_lo"], row["dc_hi"] = interval(dc_boot)
        rows.append(row)
        for i, seed in enumerate(c["seeds"]):
            seed_rows.append(
                dict(
                    target=target,
                    strategy=name,
                    seed=seed,
                    quality=quality[i].mean(),
                    usd_1k=costs[i].mean(),
                )
            )
        if target == f"{c['primary']:.0%}":
            for task, mask in masks.items():
                by_task.append(
                    dict(
                        strategy=name,
                        task=task,
                        n=mask.sum(),
                        quality=q[mask].mean(),
                        usd_1k=b[mask].mean(),
                        historical_seconds=s[mask].mean(),
                    )
                )
    frame = pd.DataFrame(rows)
    comparisons = {}
    for target, boot in samples.items():
        if PRIMARY not in boot:
            continue
        group = frame[frame.target == target].set_index("strategy")
        paired = paired_summary(boot, PRIMARY)
        for name, diff in paired.items():
            diff.update(
                quality=group.loc[PRIMARY, "quality"] - group.loc[name, "quality"],
                usd_per_1000=group.loc[PRIMARY, "usd_1k"] - group.loc[name, "usd_1k"],
            )
        comparisons[target] = paired
    return frame, pd.DataFrame(by_task), comparisons, pd.DataFrame(seed_rows)


def match(frame: pd.DataFrame) -> pd.DataFrame:
    pools = frame[~frame.strategy.isin(["oracle", "matched_mix"])]
    fixed = pools[
        pools.strategy.str.startswith("fixed_") | pools.strategy.isin(["premium", "cheapest"])
    ]
    groups = dict(list(pools.groupby("strategy")))
    groups["fixed_mixture"] = fixed
    rows = []
    for row in pools[pools.strategy == PRIMARY].itertuples():
        for name, g in groups.items():
            p = g[["usd_1k", "quality"]].to_numpy()
            rows.append(
                dict(
                    target=row.target,
                    reference_cost=row.usd_1k,
                    reference_quality=row.quality,
                    strategy=name,
                    quality_at_same_cost=mixture(p, row.usd_1k),
                    cost_at_same_quality=mixture(p[:, ::-1], row.quality, match_quality=True),
                )
            )
    return pd.DataFrame(rows)


def save_standard(out: Path, records: dict, meta: pd.DataFrame, c: dict, draws: list) -> pd.DataFrame:
    frame, tasks, comparisons, seeds = table(records, meta, c)
    eligible = ~frame.strategy.isin(["oracle", "matched_mix"])
    frame["frontier"] = False
    frame.loc[eligible, "frontier"] = pareto(
        frame.usd_1k[eligible].round(12).to_numpy(), frame.quality[eligible].round(12).to_numpy()
    )
    main = f"{c['primary']:.0%}"
    metrics = frame[frame.target == main]
    for name, data in [
        ("metrics", metrics),
        ("budget_results", frame),
        ("per_task_metrics", tasks),
        ("seeds", seeds),
        ("matched", match(frame)),
        ("permutations", pd.DataFrame(draws)),
    ]:
        data.to_csv(out / f"{name}.csv", index=False)
    dump(
        out / "statistical_results.json",
        {
            "primary": PRIMARY,
            "comparator": "lr_simple",
            "target": main,
            "direction": "primary minus comparator",
            "replicates": c["bootstrap"],
            "contrasts": comparisons,
        },
    )
    return metrics


def subset(records: dict, mask: np.ndarray) -> dict:
    return {k: {v: np.array(r[v])[:, mask] for v in ("q", "bill")} for k, r in records.items()}
