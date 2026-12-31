"""Independent audit from Parquet, path traces and V1 cluster identities. No V2 imports."""

import hashlib
import json

import numpy as np
import pandas as pd
from _bootstrap import ROOT

OUT = ROOT / "results/xroutebench_v2"
PRIVATE = ROOT / "data/raw/xroutebench_v2"


def equal(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-11)


def audit(out=OUT, private=PRIVATE):
    info = json.loads((ROOT / "results/xroutebench/experiment_manifest.json").read_text())
    c = info["config"]
    source = ROOT / "data/raw/xroutebench" / c["revision"]
    for name, expected in c["sha256"].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(name)
    rates = pd.read_parquet(source / "llm_candidates/train.parquet").set_index("model_name")
    raw = pd.read_parquet(
        source / c["configuration"] / "test.parquet",
        columns=[
            "model_name",
            "query",
            "embedding_id",
            "performance",
            "response_time",
            "response",
            "input_tokens",
            "output_tokens",
            "task_name",
        ],
    )
    raw = raw[raw.model_name.isin(c["models"])].copy()
    raw["cost"] = (
        raw.input_tokens * raw.model_name.map(rates.input_price_per_1m)
        + raw.output_tokens * raw.model_name.map(rates.output_price_per_1m)
    ) / 1000
    raw["empty"] = raw.response.str.strip().eq("")
    raw["full"] = raw.performance.eq(1).astype(int)
    ids = list(c["models"])
    first = raw[raw.model_name == ids[0]].sort_values("embedding_id")
    hashes = first["query"].map(lambda q: hashlib.sha256(q.encode()).hexdigest())
    if (
        hashlib.sha256("".join(hashes).encode()).hexdigest()
        != info["partitions"]["test"]["fingerprint"]
    ):
        raise AssertionError("Source order mismatch")

    def matrix(field):
        return raw.pivot(index="embedding_id", columns="model_name", values=field)[ids].to_numpy()

    q, b, t = map(matrix, ["full", "cost", "response_time"])
    empty = matrix("empty")
    z = empty[:, 0]
    np.testing.assert_array_equal(empty, matrix("output_tokens") == 0)
    n = len(z)
    # These are external audit references from the brief, never calibration inputs.
    equal([n, q[:, 0].sum(), z.sum(), q[z, 0].sum(), q[z, -1].sum()], [3729, 2590, 676, 0, 340])
    full = np.where(z, q[:, -1], q[:, 0])
    equal(full.sum(), 2930)
    np.testing.assert_allclose(
        [(b[:, 0] + z * b[:, -1]).mean(), (t[:, 0] + z * t[:, -1]).mean()],
        [0.14240, 3.90],
        atol=0.005,
    )
    assert round((b[:, 0] + z * b[:, -1]).mean(), 5) == 0.14240
    metrics = pd.read_csv(out / "metrics.csv").set_index(["design", "family", "target", "policy"])
    summary = pd.read_csv(out / "v1_reconciliation.csv")
    a = np.load(private / "lr.npy")
    idx = np.arange(n), a
    equal([q[idx].mean(), b[idx].mean()], summary.loc[0, ["quality", "usd_1k"]].to_numpy(float))
    checked = 0
    cases = {}
    for design in ("standard", "held_out"):
        with np.load(private / (design + ".npz")) as traces:
            for key in traces.files:
                target, name = key.split("_", 1)
                action = traces[key]
                row = metrics.loc[design, "all", target, name]
                if (action < 0).any() or (action.sum(axis=2) > 1 + 1e-12).any():
                    raise AssertionError("Invalid path probabilities")
                if (action[:, ~z, 1] != 0).any() or (
                    row.allowance == "one_call" and action[:, :, 1].any()
                ):
                    raise AssertionError("Ineligible escalation")
                direct, retry = action.mean(axis=0).T
                cheap = 1 - direct
                premium = direct + retry
                grade = q[:, 0] + premium * (q[:, -1] - q[:, 0])
                cost = cheap * b[:, 0] + premium * b[:, -1]
                time = cheap * t[:, 0] + premium * t[:, -1]
                macro = pd.Series(grade).groupby(first.task_name.to_numpy()).mean().mean()
                quant = np.quantile(
                    np.r_[t[:, 0], t[:, -1], t[:, 0] + t[:, -1]],
                    [0.5, 0.95],
                    weights=np.r_[np.maximum(0.0, cheap - retry), direct, retry],
                    method="inverted_cdf",
                )
                equal(
                    [
                        grade.mean(),
                        cost.mean(),
                        time.mean(),
                        macro,
                        1000 * (1 + retry.mean()),
                        (retry * q[:, -1]).sum(),
                        ((cheap - retry) * z + premium * empty[:, -1]).sum(),
                        *quant,
                    ],
                    [
                        row.quality,
                        row.usd_1k,
                        row.mean_s,
                        row.macro,
                        row.calls_1k,
                        row.recovered,
                        row.residual_blanks,
                        row.p50_s,
                        row.p95_s,
                    ],
                )
                if design == "standard" and target == "25%":
                    cases[name] = np.stack([grade, cost, time], axis=1)
                checked += 1
    np.testing.assert_array_equal(cases["full_retry"][:, 0], full)
    line = cases["full_retry"] - cases["cheap"]
    offset = cases["failure67"] - cases["cheap"]
    share = offset[:, 1].sum() / line[:, 1].sum()
    point = cases["cheap"] + share * line
    assert round(point[:, 0].mean() * 100, 2) == 75.75
    # Sum within original clusters first, then sample whole groups with replacement.
    old = ROOT / "data/raw/xroutebench" / info["cache_key"] / "questions.parquet"
    meta = (
        pd.read_parquet(old if old.exists() else private / "questions.parquet")
        .set_index("qid")
        .loc[hashes]
    )
    base = np.column_stack([np.ones(n), cases["gain67"] - cases["failure67"], line, offset])
    clusters = pd.DataFrame(base).groupby(meta.cluster.to_numpy()).sum().to_numpy()
    rng = np.random.default_rng(c["split_seed"])
    agg = []
    for _ in range(c["bootstrap"]):
        rows = rng.integers(len(clusters), size=len(clusters), dtype=np.int32)
        agg.append(clusters[rows].sum(axis=0))
    agg = np.array(agg)
    draws = agg[:, 1:] / agg[:, :1]
    weight = draws[:, 7] / draws[:, 4]
    assert ((weight >= 0) & (weight <= 1)).all()
    mix = weight[:, None] * draws[:, 3:6] - draws[:, 6:9]
    frozen = (
        pd.read_csv(out / "contrasts.csv")
        .query(
            "design=='standard' and family=='all' and target=='25%' and policy=='gain67' and control=='failure67'"
        )
        .iloc[0]
    )
    match = (
        pd.read_csv(out / "matched.csv")
        .query(
            "design=='standard' and target=='25%' and reference=='failure67' and interpolated=='full_retry'"
        )
        .iloc[0]
    )
    equal(
        [share, point[:, 0].mean(), point[:, 2].mean()],
        [match.right_share, match.mix_quality, match.mix_mean_s],
    )
    for j, key in enumerate(["quality", "usd_1k", "mean_s"]):
        equal(np.quantile(draws[:, j], [0.025, 0.975]), [frozen[key + "_lo"], frozen[key + "_hi"]])
        if j != 1:
            equal(
                np.quantile(mix[:, j], [0.025, 0.975]),
                [match["delta_" + key + "_lo"], match["delta_" + key + "_hi"]],
            )
    breakdown = pd.read_csv(out / "decomposition.csv").groupby(["design", "target", "reference"])
    equal(breakdown.contribution.sum(), breakdown.overall.first())
    result = dict(
        checked_policy_rows=checked,
        paired_cluster_draws=len(draws),
        test=n,
        cheap_full=int(q[:, 0].sum()),
        cheap_blank=int(z.sum()),
        premium_recoveries=int(q[z, -1].sum()),
        full_retry_answers=int(full.sum()),
        full_retry_usd_1k=float((b[:, 0] + z * b[:, -1]).mean()),
        full_retry_seconds=float((t[:, 0] + z * t[:, -1]).mean()),
        matched_retry_quality=point[:, 0].mean(),
        primary_and_matched_intervals_verified=True,
    )
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    audit()
