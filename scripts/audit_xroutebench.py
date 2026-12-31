"""Recompute test outcomes directly from source rows and cached assignments."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from _bootstrap import ROOT

OUT = ROOT / "results/xroutebench"


def audit() -> None:
    info = json.loads((OUT / "experiment_manifest.json").read_text())
    c = info["config"]
    models = list(c["models"])
    folder = ROOT / "data/raw/xroutebench"
    cache = folder / info["cache_key"]
    original = folder / c["revision"]
    columns = ["query", "performance", "model_name", "input_tokens", "output_tokens", "response_time"]
    df = pd.read_parquet(original / c["configuration"] / "test.parquet", columns=columns)
    df = df[df.model_name.isin(models)].copy()
    df["qid"] = df["query"].apply(lambda s: hashlib.sha256(s.encode()).hexdigest())
    rates = pd.read_parquet(original / "llm_candidates/train.parquet").set_index("model_name")
    df["usd"] = (
        df.input_tokens * df.model_name.map(rates.input_price_per_1m) / 1e6
        + df.output_tokens * df.model_name.map(rates.output_price_per_1m) / 1e6
    )
    meta = pd.read_parquet(cache / "questions.parquet")
    assert meta.qid.is_unique and meta.groupby("cluster").split.nunique().max() == 1
    test = meta[meta.split == "test"]
    assert set(test.qid) == set(df.qid)

    def values(field):
        return (
            df.pivot(index="qid", columns="model_name", values=field).loc[test.qid, models].to_numpy()
        )

    usd = values("usd")
    score = values("performance")
    latency = values("response_time")
    rows = np.arange(len(test))
    y = score == 1
    draws = pd.read_csv(OUT / "permutations.csv")
    expected = pd.read_csv(OUT / "seeds.csv").set_index(["target", "strategy", "seed"])
    checked = 0
    for seed in c["seeds"]:
        base = cache / "standard/1.0"
        decisions = pd.read_parquet(base / f"actions-{seed}.parquet")
        for (label, name), g in decisions.groupby(["target", "strategy"]):
            np.testing.assert_array_equal(g.question.to_numpy(), test.index.to_numpy())
            j = g.selected.to_numpy()
            np.testing.assert_allclose(g.recorded, score[rows, j], atol=1e-12)
            np.testing.assert_allclose(g.usd, usd[rows, j], atol=1e-12)
            np.testing.assert_allclose(g.seconds, latency[rows, j], atol=1e-12)
            row = expected.loc[label, name, seed]
            np.testing.assert_allclose(
                [row.quality, row.usd_1k], [y[rows, j].mean(), 1000 * usd[rows, j].mean()]
            )
            if name == "lr_text":
                shuffled = np.load(base / f"mix-{label}-{seed}.npy")
                assert np.all(np.sort(shuffled, axis=1) == np.sort(j))
                ref = draws[(draws.seed == seed) & (draws.target == label)].sort_values("trial")
                np.testing.assert_allclose(usd[rows, shuffled].sum(1), ref.total_usd)
                np.testing.assert_allclose(y[rows, shuffled].mean(1), ref.quality)
            checked += len(g)
    grouped = expected.groupby(level=["target", "strategy"])[["quality", "usd_1k"]].mean()
    budget = pd.read_csv(OUT / "budget_results.csv").set_index(["target", "strategy"])
    np.testing.assert_allclose(grouped, budget.loc[grouped.index, grouped.columns])
    key = f"{c['primary']:.0%}"
    metrics = pd.read_csv(OUT / "metrics.csv").set_index("strategy")
    assert metrics.target.eq(key).all()
    pd.testing.assert_frame_equal(metrics.drop(columns="target"), budget.loc[key], check_like=True)
    tasks = pd.read_csv(OUT / "per_task_metrics.csv")
    stats = json.loads((OUT / "statistical_results.json").read_text())["contrasts"][key]
    for name, r in metrics.iterrows():
        g = tasks[tasks.strategy == name]
        assert g.n.sum() == len(test)
        np.testing.assert_allclose(
            [np.average(g.quality, weights=g.n), g.quality.mean()], [r.quality, r.macro]
        )
        np.testing.assert_allclose(
            stats[name]["quality"], metrics.loc["lr_text", "quality"] - r.quality, atol=1e-12
        )
    assert np.isclose(y.max(1).mean(), budget.loc[("open", "oracle"), "quality"])
    assert (
        len(list((OUT / "figures").glob("*.png"))) == len(list((OUT / "figures").glob("*.svg"))) == 12
    )
    print(
        f"Verified {checked:,} direct actions and {len(draws):,} exact-mix permutations against source records."
    )
    print(
        f"Checked {len(budget)} budget rows, {len(tasks)} task rows and {len(metrics)} main comparisons."
    )


if __name__ == "__main__":
    audit()
