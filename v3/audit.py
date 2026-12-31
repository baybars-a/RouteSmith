"""Separate arithmetic using original candidate rows and V1 model selections."""

import numpy as np
import pandas as pd
from v3.inputs import C, SOURCE, TRACES, V1, MODELS


def check_diagnostic(table):
    prices = pd.read_parquet(SOURCE / "llm_candidates/train.parquet").set_index("model_name")
    source = pd.read_parquet(
        SOURCE / "llmrouter_generic/test.parquet",
        columns=[
            "model_name",
            "embedding_id",
            "input_tokens",
            "output_tokens",
            "response_time",
            "response",
            "performance",
        ],
    )

    def rows(name):
        r = source[source.model_name == name].sort_values("embedding_id").reset_index(drop=True)
        rate = prices.loc[name]
        r["charge"] = (
            r.input_tokens * rate.input_price_per_1m + r.output_tokens * rate.output_price_per_1m
        )
        return r

    a, b = map(rows, MODELS)
    np.testing.assert_array_equal(a.embedding_id, b.embedding_id)
    meta = pd.read_parquet(TRACES / "questions.parquet").query("split=='test'")
    selected = []
    for seed in C["seeds"]:
        g = pd.read_parquet(
            V1 / "standard/1.0" / f"actions-{seed}.parquet",
            filters=[("target", "==", "25%"), ("strategy", "==", "paired_gbt_text")],
        )
        selected.append(g.set_index("question").loc[meta.index].selected.to_numpy() == 3)
    selected = np.array(selected)
    blanks = np.array([type(x) is str and not x.strip() for x in a.response])
    extra = selected.mean(0) * (b.charge - a.charge).to_numpy()
    inc = blanks * b.charge.to_numpy()
    prob = extra.sum() / inc.sum()
    combined = a.response_time.to_numpy() + b.response_time.to_numpy()
    expected = [
        [67.77, 64.58, -3.20],
        [70.92, 70.11, -0.81],
        [71.52, 73.04, 1.52],
        [71.76, 74.12, 2.36],
        [72.29, 75.75, 3.47],
    ]
    cols = [extra, inc]
    for i, r in enumerate(table.itertuples()):
        limit = [5, 8, 10, 12, np.inf][i]
        low = (a.performance.eq(1) & a.response_time.le(limit)).to_numpy()
        high = (b.performance.eq(1) & b.response_time.le(limit)).to_numpy()
        recovered = blanks & b.performance.eq(1).to_numpy() & (combined <= limit)
        tree = np.where(selected, high, low).mean(axis=0)
        all_retry = np.where(blanks, recovered, low)
        q = low.mean() * (1 - prob) + all_retry.mean() * prob
        np.testing.assert_allclose(
            [r.tree, r.matched_retry, r.delta, r.share, r.full_retry_recovered, r.usd_1k],
            [
                tree.mean(),
                q,
                q - tree.mean(),
                prob,
                recovered.sum(),
                (a.charge.mean() + extra.mean()) / 1000,
            ],
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_allclose(
            np.array([r.tree, r.matched_retry, r.delta]) * 100, expected[i], atol=0.005, rtol=0
        )
        cols.extend([low - tree, all_retry.astype(float) - low])
    np.testing.assert_array_equal(table.full_retry_recovered.iloc[[1, 2, 4]], [134, 247, 340])
    # Aggregate sums within cluster before drawing, independent of the weight matrix.
    groups = (
        pd.DataFrame(np.column_stack([np.ones(len(a))] + cols))
        .groupby(meta.cluster.to_numpy())
        .sum()
        .to_numpy()
    )
    rng = np.random.default_rng(2026)
    sims = np.stack(
        [
            groups[rng.integers(len(groups), size=len(groups), dtype=np.int32)].sum(0)
            for _ in range(2000)
        ]
    )
    p = sims[:, 1] / sims[:, 2]
    valid = (p >= 0) & (p <= 1)
    np.testing.assert_array_equal(table.valid_draws.to_numpy(), np.full(5, valid.sum()))
    if valid.all():
        diff = (sims[:, 3::2] + p[:, None] * sims[:, 4::2]) / sims[:, 0, None]
        np.testing.assert_allclose(
            np.quantile(diff, [0.025, 0.975], axis=0),
            table[["lo", "hi"]].to_numpy().T,
            rtol=0,
            atol=1e-12,
        )


def independent_ledger(out):
    """Rebuild the controller on source rows using an allowance balance in micro-USD."""
    import hashlib

    frame = pd.read_csv(out / "orders.csv", keep_default_na=False)
    df = frame[(frame.policy == "controller") & (frame.breakdown == "all")]
    old = pd.read_parquet(V1 / "questions.parquet")
    catalog = pd.read_parquet(SOURCE / "llm_candidates/train.parquet").set_index("model_name")

    def pair(split):
        raw = pd.read_parquet(
            SOURCE / f"llmrouter_generic/{split}.parquet",
            columns=[
                "query",
                "embedding_id",
                "response_time",
                "performance",
                "response",
                "model_name",
                "input_tokens",
                "output_tokens",
            ],
            filters=[("model_name", "in", MODELS)],
        )
        raw["qid"] = raw.pop("query").map(lambda q: hashlib.sha256(q.encode()).hexdigest())
        pair = []
        for name in MODELS:
            r = raw[raw.model_name == name].sort_values("embedding_id").drop_duplicates("qid")
            r = r.set_index("qid")
            rate = catalog.loc[name]
            r = r.assign(
                price=r.input_tokens * rate.input_price_per_1m
                + r.output_tokens * rate.output_price_per_1m
            )
            pair.append(r)
        return pair

    valid = pair("train")
    test = pair("test")
    checked = 0
    for family, part in df.groupby("excluded"):
        excluded = old.family.eq(family)
        val = old[old.split.eq("validation") & ~old.cluster.isin(old.cluster[excluded])]
        a, b = [r.loc[val.qid] for r in valid]
        blanks = a.response.map(lambda s: isinstance(s, str) and not s.strip())
        price = b.price[blanks].mean()
        duration = b.response_time[blanks].median()
        meta = old[old.split.eq("test") & (excluded if family != "none" else True)]
        left, right = [r.loc[meta.qid] for r in test]
        entries = list(
            zip(
                left.price,
                right.price,
                left.response_time,
                right.response_time,
                left.performance.eq(1),
                right.performance.eq(1),
                left.response.str.strip().eq(""),
            )
        )
        rank = meta.family.map({v: i for i, v in enumerate(C["families"])}).to_list()
        for row in part.itertuples():
            f = int(row.target[:-1]) / 100
            allowance = (1 - f) * a.price.mean() + f * b.price.mean()
            indices = list(np.random.default_rng([row.order_seed, 300]).permutation(len(entries)))
            if row.order != "shuffled":
                indices.sort(key=rank.__getitem__, reverse=row.order == "reverse")
            remaining = peak = 0.0
            times = []
            retries = credit = on_time = skip_time = skip_bill = 0
            deadline = float("inf") if row.deadline == "unlimited" else int(row.deadline)
            for index in indices:
                low, high, elapsed, extra, passed, win, empty = entries[index]
                remaining += allowance - low
                if empty:
                    if elapsed + duration > deadline:
                        skip_time += 1
                    elif remaining + 1e-6 < price:
                        skip_bill += 1
                    else:
                        retries += 1
                        remaining -= high
                        elapsed += extra
                        passed = win
                peak = max(peak, -remaining)
                credit += int(passed)
                on_time += int(passed and elapsed <= deadline)
                times.append(elapsed)
            n = len(entries)
            np.testing.assert_allclose(
                [
                    row.cap_1k,
                    row.usd_1k,
                    row.final_excess_usd,
                    row.peak_excess_usd,
                    row.eventual,
                    row.on_time,
                    row.attempts,
                    row.skipped_time,
                    row.skipped_budget,
                    row.p95_s,
                ],
                [
                    allowance / 1000,
                    (allowance - remaining / n) / 1000,
                    max(0, -remaining) / 1e6,
                    peak / 1e6,
                    credit / n,
                    on_time / n,
                    n + retries,
                    skip_time,
                    skip_bill,
                    sorted(times)[int(np.ceil(0.95 * n)) - 1],
                ],
                atol=1e-11,
                rtol=0,
            )
            checked += 1
    if checked != 350:
        raise ValueError("Incomplete independent audit")
    return checked
