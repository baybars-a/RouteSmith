"""Secondary diagnostics. Match fixed anchors in expectation with paired uncertainty."""

from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.statistical_analysis import weights


def fixed_comparison(records: dict, meta: pd.DataFrame, c: dict, out: Path) -> None:
    """No policies are chosen here. Resample both the reference line and the router."""
    w = weights(meta.cluster.to_numpy(), c["bootstrap"], c["split_seed"])
    fractions = {f"{v:.0%}": v for v in c["targets"]}
    rows = []
    first = next(iter(fractions))

    def stats(record):
        a = np.column_stack((np.mean(record["q"], axis=0), 1000 * np.mean(record["bill"], axis=0)))
        return np.vstack([a.mean(0), w @ a]).T

    q0, c0 = stats(records[first, "cheapest"])
    q1, c1 = stats(records[first, "premium"])
    for (target, name), record in records.items():
        if target not in fractions or name in {"oracle", "matched_mix"}:
            continue
        q, b = stats(record)
        f = fractions[target]
        share = np.divide(b - c0, c1 - c0, out=np.full_like(b, np.nan), where=c1 != c0)
        quality_share = np.divide(q - q0, q1 - q0, out=np.full_like(q, np.nan), where=q1 != q0)
        equal = q - (q0 + share * (q1 - q0))
        equal[(share < -1e-10) | (share > 1 + 1e-10)] = np.nan
        same_quality = b - (c0 + quality_share * (c1 - c0))
        same_quality[(quality_share < -1e-10) | (quality_share > 1 + 1e-10)] = np.nan
        row = dict(
            target=target,
            strategy=name,
            premium_probability=f,
            mixture_quality=q0[0] + f * (q1[0] - q0[0]),
            mixture_usd_1k=c0[0] + f * (c1[0] - c0[0]),
        )
        for k, values in [
            ("delta_quality", q - (q0 + f * (q1 - q0))),
            ("delta_usd_1k", b - (c0 + f * (c1 - c0))),
            ("matched_quality_gain", equal),
            ("matched_extra_usd_1k", same_quality),
        ]:
            row[k] = values[0]
            # Only report intervals supported throughout the resampled range.
            if np.isfinite(values).all():
                row[k + "_lo"], row[k + "_hi"] = np.quantile(values[1:], [0.025, 0.975])
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "fixed_comparison.csv", index=False)
